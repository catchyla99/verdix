"""
Batched, resumable SC judgements ingestion from the large ZIP file.

Processes PDFs in sorted (alphabetical) order so last_pdf_index is a stable
resume point. Stops after --chunk-limit chunks (default 10,000) per run.
Re-run the same command to continue from where you left off.

Usage:
  python scripts/ingest_sc.py                      # first/resume run, 10k chunk limit
  python scripts/ingest_sc.py --chunk-limit 5000   # stop after 5k chunks
  python scripts/ingest_sc.py --reset              # clear SC checkpoint, start fresh
  python scripts/ingest_sc.py --status             # show checkpoint status only
"""
import os, sys, io, re, json, time, logging, gc, argparse, zipfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

DATA_NEW  = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data_new"))
ZIP_PATH  = os.path.join(DATA_NEW, "Supreme court judgements.zip")
CKPT_PATH = os.path.join(DATA_NEW, "sc_checkpoint.json")
LOG_PATH  = os.path.join(DATA_NEW, "sc_ingestion_log.txt")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8"),
    ],
)
log = logging.getLogger()


def load_checkpoint() -> dict:
    if os.path.exists(CKPT_PATH):
        with open(CKPT_PATH) as f:
            return json.load(f)
    return {
        "last_pdf_index": 0,
        "total_chunks_uploaded": 0,
        "total_pdfs_done": 0,
    }


def save_checkpoint(ckpt: dict):
    with open(CKPT_PATH, "w") as f:
        json.dump(ckpt, f, indent=2)


def extract_year(name: str) -> int | None:
    m = re.search(r"(19|20)\d{2}", name)
    return int(m.group()) if m else None


def extract_case_name(text: str, pdf_name: str) -> str:
    """Try to extract 'Petitioner vs Respondent' from the first 600 chars of PDF text.
    Falls back to JUDIS ID derived from filename."""
    header = text[:600].replace("\n", " ")
    # Common SC format: "X  Versus  Y" or "X vs. Y" or "X v. Y"
    m = re.search(
        r"([A-Z][A-Za-z\s\.&,\(\)]{5,60})\s+(?:Versus|versus|vs\.?|v\.)\s+([A-Z][A-Za-z\s\.&,\(\)]{5,60})",
        header,
    )
    if m:
        petitioner = m.group(1).strip()[:50]
        respondent = m.group(2).strip()[:50]
        return f"{petitioner} v. {respondent}"
    # Fall back to JUDIS number from filename
    judis = re.search(r"judis__(\d+)", pdf_name)
    if judis:
        return f"SC/JUDIS#{judis.group(1)}"
    return pdf_name.replace(".pdf", "").replace("-0___jonew__judis__", "SC/")


def extract_text(zf: zipfile.ZipFile, name: str) -> str:
    try:
        import fitz
        with zf.open(name) as f:
            data = f.read()
        doc = fitz.open(stream=io.BytesIO(data), filetype="pdf")
        text = "".join(page.get_text() for page in doc)
        doc.close()
        return text
    except Exception:
        return ""


def run(chunk_limit: int, batch_size: int, reset: bool):
    from data.processing.chunker import section_aware_chunk
    from data.upload.qdrant_uploader import upload_documents, get_client
    from rag.embedder import embed_batch
    import config

    if not os.path.exists(ZIP_PATH):
        log.error(f"ZIP not found: {ZIP_PATH}")
        sys.exit(1)

    client = get_client()
    try:
        info = client.get_collection(config.COLLECTION_NAME)
        log.info(f"Qdrant OK — {info.points_count} vectors currently in collection")
    except Exception as e:
        log.error(f"Qdrant connection failed: {e}")
        sys.exit(1)

    if reset:
        if os.path.exists(CKPT_PATH):
            os.remove(CKPT_PATH)
        log.info("SC checkpoint cleared. Starting from beginning.")
    ckpt = load_checkpoint()

    log.info("=" * 60)
    log.info("SC JUDGEMENTS INGESTION")
    log.info(f"  ZIP: {ZIP_PATH}")
    log.info(f"  Chunk limit this run: {chunk_limit}")
    log.info(f"  Resuming from PDF index: {ckpt['last_pdf_index']}")
    log.info(f"  Total SC chunks uploaded so far: {ckpt['total_chunks_uploaded']}")
    log.info("=" * 60)

    t_start = time.time()
    chunks_this_run = 0
    pdfs_this_run   = 0
    buffer: list[dict] = []

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        all_entries = sorted(n for n in zf.namelist() if n.lower().endswith(".pdf"))
        total_pdfs = len(all_entries)
        log.info(f"  ZIP contains {total_pdfs} PDFs (sorted alphabetically)")
        log.info(f"  Starting at index {ckpt['last_pdf_index']} of {total_pdfs}")

        for idx in range(ckpt["last_pdf_index"], total_pdfs):
            if chunks_this_run >= chunk_limit:
                log.info(f"\n  Chunk limit ({chunk_limit}) reached. Stopping.")
                break

            pdf_name = all_entries[idx]
            text = extract_text(zf, pdf_name)

            if len(text) < 200:
                ckpt["last_pdf_index"] = idx + 1
                ckpt["total_pdfs_done"] += 1
                save_checkpoint(ckpt)
                continue

            chunks_raw = section_aware_chunk(text)
            year = extract_year(pdf_name)
            case_name = extract_case_name(text, pdf_name)

            for i, c in enumerate(chunks_raw):
                buffer.append({
                    "chunk_text": c["chunk_text"],
                    "section_title": c["section_title"],
                    "source_type": "judgement",
                    "source_name": "Supreme Court of India",
                    "category": "criminal",
                    "court": "Supreme Court",
                    "year": year,
                    "old_code_ref": None,
                    "case_name": case_name,
                    "citation": None,
                    "indiankanoon_url": None,
                    "source_file": pdf_name,
                    "chunk_index": i,
                    "total_chunks": len(chunks_raw),
                })

            ckpt["last_pdf_index"] = idx + 1
            ckpt["total_pdfs_done"] += 1
            pdfs_this_run += 1

            # Flush buffer when it hits batch_size
            while len(buffer) >= batch_size:
                batch = buffer[:batch_size]
                buffer = buffer[batch_size:]

                texts = [d["chunk_text"] for d in batch]
                log.info(f"  Embedding batch of {len(batch)} chunks (PDF {idx+1}/{total_pdfs}, "
                         f"{chunks_this_run}/{chunk_limit} chunks this run)...")

                for attempt in range(2):
                    try:
                        embeddings = embed_batch(texts, batch_size=64, show_progress=False)
                        break
                    except Exception as e:
                        if attempt == 0:
                            log.warning(f"  Embed failed, retrying: {e}")
                            time.sleep(2)
                        else:
                            save_checkpoint(ckpt)
                            log.error(f"  Embed FAILED. Checkpoint saved at PDF index {ckpt['last_pdf_index']}.")
                            raise

                upload_documents(batch, embeddings, batch_size=100, client=client)
                chunks_this_run += len(batch)
                ckpt["total_chunks_uploaded"] += len(batch)
                save_checkpoint(ckpt)

                elapsed = time.time() - t_start
                rate = chunks_this_run / elapsed if elapsed > 0 else 0
                remaining = chunk_limit - chunks_this_run
                eta_s = remaining / rate if rate > 0 else 0
                log.info(f"  ✓ {chunks_this_run}/{chunk_limit} chunks | "
                         f"{ckpt['total_pdfs_done']} PDFs done | "
                         f"rate={rate:.1f} chunks/s | ETA ~{eta_s/60:.1f} min")

                del embeddings, batch, texts
                gc.collect()

        # Flush any remaining buffer at the end
        if buffer and chunks_this_run < chunk_limit:
            remaining_space = chunk_limit - chunks_this_run
            flush = buffer[:remaining_space]
            texts = [d["chunk_text"] for d in flush]
            log.info(f"  Flushing final buffer: {len(flush)} chunks...")

            for attempt in range(2):
                try:
                    embeddings = embed_batch(texts, batch_size=64, show_progress=False)
                    break
                except Exception as e:
                    if attempt == 0:
                        log.warning(f"  Embed failed, retrying: {e}")
                        time.sleep(2)
                    else:
                        save_checkpoint(ckpt)
                        raise

            upload_documents(flush, embeddings, batch_size=100, client=client)
            chunks_this_run += len(flush)
            ckpt["total_chunks_uploaded"] += len(flush)
            save_checkpoint(ckpt)
            del embeddings, flush, texts
            gc.collect()

    elapsed = time.time() - t_start
    final_count = client.count(collection_name=config.COLLECTION_NAME).count
    est_mb = final_count * 7.5 / 1024  # ~7.5KB per chunk avg

    log.info(f"\n{'='*60}")
    log.info(f"RUN COMPLETE")
    log.info(f"  Chunks uploaded this run : {chunks_this_run}")
    log.info(f"  PDFs processed this run  : {pdfs_this_run}")
    log.info(f"  Total SC chunks ever     : {ckpt['total_chunks_uploaded']}")
    log.info(f"  Total SC PDFs ever       : {ckpt['total_pdfs_done']}")
    log.info(f"  Resume index             : {ckpt['last_pdf_index']} / {total_pdfs}")
    log.info(f"  Total Qdrant vectors now : {final_count}")
    log.info(f"  Est. Qdrant storage      : ~{est_mb:.0f} MB / 1024 MB free tier")
    log.info(f"  Time this run            : {elapsed:.0f}s ({elapsed/60:.1f} min)")
    log.info(f"  Log saved to             : {LOG_PATH}")
    if ckpt["last_pdf_index"] < total_pdfs:
        log.info(f"\n  To continue: python scripts/ingest_sc.py")
    else:
        log.info(f"\n  All {total_pdfs} SC PDFs have been processed!")
    log.info(f"{'='*60}")


def show_status():
    ckpt = load_checkpoint()
    log.info("SC Ingestion Status:")
    log.info(f"  last_pdf_index       : {ckpt['last_pdf_index']}")
    log.info(f"  total_chunks_uploaded: {ckpt['total_chunks_uploaded']}")
    log.info(f"  total_pdfs_done      : {ckpt['total_pdfs_done']}")
    if os.path.exists(ZIP_PATH):
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            total = len([n for n in zf.namelist() if n.lower().endswith(".pdf")])
        log.info(f"  total PDFs in ZIP    : {total}")
        log.info(f"  remaining            : {total - ckpt['last_pdf_index']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-limit", type=int, default=10000, help="Stop after N chunks uploaded (default 10000)")
    parser.add_argument("--batch",       type=int, default=300,   help="Embed/upload batch size (default 300)")
    parser.add_argument("--reset",       action="store_true",     help="Clear SC checkpoint and start from beginning")
    parser.add_argument("--status",      action="store_true",     help="Show checkpoint status and exit")
    args = parser.parse_args()

    if args.status:
        show_status()
    else:
        run(chunk_limit=args.chunk_limit, batch_size=args.batch, reset=args.reset)
