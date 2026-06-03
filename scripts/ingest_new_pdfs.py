"""
Ingest specific new PDF files into Qdrant without touching the main checkpoint.

Usage:
  python scripts/ingest_new_pdfs.py --files "the_code_of_criminal_procedure,_1973.pdf"
  python scripts/ingest_new_pdfs.py --files "file1.pdf" "file2.pdf"
  python scripts/ingest_new_pdfs.py --all   # process all PDFs not yet indexed
"""
import os, sys, time, logging, gc, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

DATA_NEW = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data_new"))
LOG_PATH = os.path.join(DATA_NEW, "ingest_new_pdfs_log.txt")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8"),
    ],
)
log = logging.getLogger()


def run(filenames: list[str], batch_size: int = 300, start_batch: int = 0):
    from data.ingestion.pdf_ingestion import _infer_meta
    from data.processing.chunker import section_aware_chunk
    from data.upload.qdrant_uploader import upload_documents, get_client
    from rag.embedder import embed_batch
    import fitz

    client = get_client()

    # Verify Qdrant
    try:
        info = client.get_collection(
            __import__("config").COLLECTION_NAME
        )
        log.info(f"Qdrant OK — collection has {info.points_count} vectors before this run")
    except Exception as e:
        log.error(f"Qdrant connection failed: {e}")
        sys.exit(1)

    total_chunks_uploaded = 0
    t_start = time.time()

    for filename in filenames:
        path = os.path.join(DATA_NEW, filename)
        if not os.path.exists(path):
            log.error(f"  File not found: {path}")
            continue

        log.info(f"\n-- Processing: {filename}")
        meta = _infer_meta(filename)
        log.info(f"  Inferred metadata: source_name='{meta['source_name']}' category='{meta['category']}' year={meta['year']}")

        try:
            doc = fitz.open(path)
            text = "".join(page.get_text() for page in doc)
            doc.close()
        except Exception as e:
            log.error(f"  PDF read failed: {e}")
            continue

        if len(text) < 200:
            log.warning(f"  Text too short ({len(text)} chars), skipping")
            continue

        log.info(f"  Extracted {len(text):,} chars of text")
        chunks_raw = section_aware_chunk(text)
        total = len(chunks_raw)
        log.info(f"  Chunked into {total} chunks")

        documents = [
            {
                "chunk_text": c["chunk_text"],
                "section_title": c["section_title"],
                "source_type": "act",
                "source_name": meta["source_name"],
                "category": meta["category"],
                "court": meta["court"],
                "year": meta["year"],
                "old_code_ref": meta.get("old_code_ref"),
                "case_name": None,
                "citation": None,
                "indiankanoon_url": None,
                "source_file": filename,
                "chunk_index": i,
                "total_chunks": total,
            }
            for i, c in enumerate(chunks_raw)
        ]

        # Embed + upload in batches
        n_batches = (total + batch_size - 1) // batch_size
        for batch_num_0, batch_start in enumerate(range(0, total, batch_size)):
            batch_num = batch_num_0 + 1

            if batch_num_0 < start_batch:
                log.info(f"  Skipping batch {batch_num}/{n_batches} (already uploaded)")
                continue

            batch = documents[batch_start: batch_start + batch_size]
            texts = [d["chunk_text"] for d in batch]

            log.info(f"  Embedding batch {batch_num}/{n_batches} ({len(batch)} chunks)...")
            embeddings = None
            for attempt in range(2):
                try:
                    embeddings = embed_batch(texts, batch_size=64, show_progress=False)
                    break
                except Exception as e:
                    if attempt == 0:
                        log.warning(f"  Embed failed, retrying: {e}")
                        time.sleep(2)
                    else:
                        log.error(f"  Embed FAILED: {e}")
                        raise

            # Upload with retry, smaller sub-batch to avoid write timeouts
            for attempt in range(3):
                try:
                    upload_documents(batch, embeddings, batch_size=20, client=client)
                    break
                except Exception as e:
                    if attempt < 2:
                        log.warning(f"  Upload failed (attempt {attempt+1}), retrying in 5s: {e}")
                        time.sleep(5)
                    else:
                        log.error(f"  Upload FAILED after 3 attempts: {e}")
                        raise

            total_chunks_uploaded += len(batch)
            log.info(f"  Uploaded batch {batch_num}/{n_batches} — {total_chunks_uploaded} chunks uploaded this run")

            del embeddings, batch, texts
            gc.collect()

        log.info(f"  ✓ {filename} done — {total} chunks")

    elapsed = time.time() - t_start
    import config
    final_count = client.count(collection_name=config.COLLECTION_NAME).count
    log.info(f"\n{'='*55}")
    log.info(f"DONE. Uploaded {total_chunks_uploaded} chunks in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    log.info(f"Total vectors in Qdrant now: {final_count}")
    log.info(f"Log saved to: {LOG_PATH}")
    log.info(f"{'='*55}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--files",       nargs="+", required=True, help="PDF filenames in data_new/ to ingest")
    parser.add_argument("--batch",       type=int, default=300,   help="Embed batch size (default 300)")
    parser.add_argument("--start-batch", type=int, default=0,     help="Skip first N batches (for resuming after partial upload)")
    args = parser.parse_args()
    run(filenames=args.files, batch_size=args.batch, start_batch=args.start_batch)
