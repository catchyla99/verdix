"""
Streaming ingestion pipeline with checkpoint/resume and crash detection.

Usage:
  python scripts/run_ingestion.py                  # resume from checkpoint
  python scripts/run_ingestion.py --reset          # wipe Qdrant and start fresh
  python scripts/run_ingestion.py --skip-sc        # skip SC judgements
  python scripts/run_ingestion.py --sc-max 500     # cap SC PDFs
  python scripts/run_ingestion.py --batch 300      # embed/upload batch size (default 300)

Checkpoint saves after EVERY batch, so a crash mid-source is safe to resume.
"""
import os, sys, json, time, logging, gc
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse

DATA_NEW  = os.path.join(os.path.dirname(__file__), "..", "data_new")
LOG_PATH  = os.path.join(DATA_NEW, "ingestion_log.txt")
CKPT_PATH = os.path.join(DATA_NEW, "ingestion_checkpoint.json")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8"),
    ],
)
log = logging.getLogger()


# ── Checkpoint helpers ────────────────────────────────────────────────────────

def load_checkpoint() -> dict:
    if os.path.exists(CKPT_PATH):
        with open(CKPT_PATH) as f:
            return json.load(f)
    return {
        "completed_sources": [],
        "current_source": None,
        "current_batch": 0,
        "total_uploaded": 0,
    }


def save_checkpoint(ckpt: dict):
    with open(CKPT_PATH, "w") as f:
        json.dump(ckpt, f, indent=2)


# ── Pre-flight check ──────────────────────────────────────────────────────────

def preflight_check(client) -> bool:
    """Verify Qdrant is reachable and collection exists before starting."""
    try:
        client.get_collections()
        log.info("✓ Qdrant connection OK")
        return True
    except Exception as e:
        log.error(f"✗ Qdrant connection FAILED: {e}")
        log.error("  Check QDRANT_URL and QDRANT_API_KEY in .env")
        return False


# ── Core: embed + upload a source in batches with per-batch checkpointing ─────

def process_source(source_name: str, docs: list, client, batch_size: int, ckpt: dict, resume_batch: int = 0) -> int:
    from data.upload.qdrant_uploader import upload_documents
    from rag.embedder import embed_batch

    total = len(docs)
    if total == 0:
        log.info(f"  {source_name}: 0 docs, skipping")
        return 0

    uploaded = 0
    batches = list(range(0, total, batch_size))
    n_batches = len(batches)

    for batch_num, start in enumerate(batches):
        if batch_num < resume_batch:
            uploaded += min(batch_size, total - start)
            continue

        batch = docs[start : start + batch_size]
        texts = [d["chunk_text"] for d in batch]

        # ── Embed with 1 retry ────────────────────────────────────────────────
        embeddings = None
        for attempt in range(2):
            try:
                embeddings = embed_batch(texts, batch_size=64, show_progress=False)
                break
            except Exception as e:
                if attempt == 0:
                    log.warning(f"  Embed failed (attempt 1), retrying: {e}")
                    time.sleep(2)
                else:
                    log.error(f"  ✗ Embed FAILED after 2 attempts at batch {batch_num}/{n_batches}: {e}")
                    log.error(f"  Checkpoint saved at batch {batch_num}. Run again to resume.")
                    ckpt["current_source"] = source_name
                    ckpt["current_batch"] = batch_num
                    save_checkpoint(ckpt)
                    raise

        # ── Upload with 1 retry ───────────────────────────────────────────────
        for attempt in range(2):
            try:
                upload_documents(batch, embeddings, batch_size=100, client=client)
                break
            except Exception as e:
                if attempt == 0:
                    log.warning(f"  Upload failed (attempt 1), retrying: {e}")
                    time.sleep(3)
                else:
                    log.error(f"  ✗ Upload FAILED after 2 attempts at batch {batch_num}/{n_batches}: {e}")
                    log.error(f"  Checkpoint saved at batch {batch_num}. Run again to resume.")
                    ckpt["current_source"] = source_name
                    ckpt["current_batch"] = batch_num
                    save_checkpoint(ckpt)
                    raise

        uploaded += len(batch)
        ckpt["total_uploaded"] += len(batch)
        ckpt["current_source"] = source_name
        ckpt["current_batch"] = batch_num + 1
        save_checkpoint(ckpt)

        log.info(f"  [{source_name}] batch {batch_num+1}/{n_batches} — {uploaded}/{total} done | total in Qdrant: {ckpt['total_uploaded']}")

        del embeddings, batch, texts
        gc.collect()

    return uploaded


# ── Main ──────────────────────────────────────────────────────────────────────

def run(reset: bool, skip_sc: bool, sc_max: int, qa_max: int, batch_size: int):
    from data.ingestion.qa_loader import load_qa
    from data.ingestion.csv_loader import load_csv_data
    from data.ingestion.pdf_ingestion import load_pdfs
    from data.upload.qdrant_uploader import create_collection, get_client

    log.info("=" * 60)
    log.info("VERDIX INGESTION PIPELINE")
    log.info("=" * 60)

    client = get_client()

    if not preflight_check(client):
        sys.exit(1)

    if reset:
        log.info("--reset: wiping Qdrant collection and checkpoint")
        create_collection(client, force_recreate=True)
        if os.path.exists(CKPT_PATH):
            os.remove(CKPT_PATH)
        ckpt = {"completed_sources": [], "current_source": None, "current_batch": 0, "total_uploaded": 0}
    else:
        create_collection(client, force_recreate=False)
        ckpt = load_checkpoint()
        if ckpt["completed_sources"]:
            log.info(f"Resuming. Completed: {ckpt['completed_sources']}")
            log.info(f"Total uploaded so far: {ckpt['total_uploaded']}")
        if ckpt.get("current_source"):
            log.info(f"Will resume '{ckpt['current_source']}' from batch {ckpt.get('current_batch', 0)}")

    t_start = time.time()

    # ── Source 1: Q&A ─────────────────────────────────────────────────────────
    if "qa" not in ckpt["completed_sources"]:
        resume_batch = ckpt.get("current_batch", 0) if ckpt.get("current_source") == "qa" else 0
        log.info(f"\n[1/3] Loading Q&A datasets...")
        qa_docs = load_qa(max_per_file=qa_max)
        log.info(f"  -> {len(qa_docs)} chunks | batch_size={batch_size}")
        process_source("qa", qa_docs, client, batch_size, ckpt, resume_batch)
        del qa_docs; gc.collect()
        ckpt["completed_sources"].append("qa")
        ckpt["current_source"] = None
        ckpt["current_batch"] = 0
        save_checkpoint(ckpt)
        log.info(f"  ✓ Q&A done. Running total: {ckpt['total_uploaded']}")
    else:
        log.info("[1/3] Q&A already done, skipping")

    # ── Source 2: CSV/JSON ────────────────────────────────────────────────────
    if "csv" not in ckpt["completed_sources"]:
        resume_batch = ckpt.get("current_batch", 0) if ckpt.get("current_source") == "csv" else 0
        log.info(f"\n[2/3] Loading structured CSV/JSON data...")
        csv_docs = load_csv_data()
        log.info(f"  -> {len(csv_docs)} chunks | batch_size={batch_size}")
        process_source("csv", csv_docs, client, batch_size, ckpt, resume_batch)
        del csv_docs; gc.collect()
        ckpt["completed_sources"].append("csv")
        ckpt["current_source"] = None
        ckpt["current_batch"] = 0
        save_checkpoint(ckpt)
        log.info(f"  ✓ CSV done. Running total: {ckpt['total_uploaded']}")
    else:
        log.info("[2/3] CSV already done, skipping")

    # ── Source 3: PDFs ────────────────────────────────────────────────────────
    if "pdf" not in ckpt["completed_sources"]:
        resume_batch = ckpt.get("current_batch", 0) if ckpt.get("current_source") == "pdf" else 0
        log.info(f"\n[3/3] Loading PDFs...")
        pdf_docs = load_pdfs()
        log.info(f"  -> {len(pdf_docs)} chunks | batch_size={batch_size}")
        process_source("pdf", pdf_docs, client, batch_size, ckpt, resume_batch)
        del pdf_docs; gc.collect()
        ckpt["completed_sources"].append("pdf")
        ckpt["current_source"] = None
        ckpt["current_batch"] = 0
        save_checkpoint(ckpt)
        log.info(f"  ✓ PDF done. Running total: {ckpt['total_uploaded']}")
    else:
        log.info("[3/3] PDF already done, skipping")

    elapsed = time.time() - t_start
    log.info(f"\n{'='*60}")
    log.info(f"DONE. {ckpt['total_uploaded']} chunks in Qdrant.")
    log.info(f"Total time this run: {elapsed:.0f}s ({elapsed/60:.1f} min)")
    log.info(f"Run scripts/verify_qdrant.py to test search quality.")
    log.info(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset",   action="store_true", help="Wipe Qdrant collection and checkpoint, start fresh")
    parser.add_argument("--skip-sc", action="store_true", help="Skip SC judgements")
    parser.add_argument("--sc-max",  type=int, default=500, help="Max SC PDFs (default 500)")
    parser.add_argument("--qa-max",  type=int, default=None, help="Cap Q&A records per file")
    parser.add_argument("--batch",   type=int, default=300, help="Embed/upload batch size (default 300)")
    args = parser.parse_args()

    run(
        reset=args.reset,
        skip_sc=args.skip_sc,
        sc_max=args.sc_max,
        qa_max=args.qa_max,
        batch_size=args.batch,
    )
