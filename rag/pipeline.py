from rag.embedder import embed_query
from rag.retriever import search, get_client
from rag.generator import stream_response
from rag.code_mapper import enrich_query
from qdrant_client.models import Filter, FieldCondition, MatchValue
import config

MAX_QA_RESULTS = 3  # max Q&A chunks allowed in any response


def _fetch_judgement_headers(chunks: list[dict]) -> list[dict]:
    """For each unique SC judgement in chunks, fetch its chunk_index=0 (the header
    with parties, date, bench). Adds context without bloating top_k results."""
    seen_cases = set()
    header_chunks = []

    for c in chunks:
        if c.get("source_type") != "judgement":
            continue
        case = c.get("case_name")
        if not case or case in seen_cases:
            continue
        if c.get("chunk_index", 0) == 0:
            seen_cases.add(case)
            continue  # already have the header in results

        seen_cases.add(case)
        try:
            client = get_client()
            results, _ = client.scroll(
                collection_name=config.COLLECTION_NAME,
                scroll_filter=Filter(must=[
                    FieldCondition(key="case_name", match=MatchValue(value=case)),
                    FieldCondition(key="chunk_index", match=MatchValue(value=0)),
                ]),
                limit=1,
                with_payload=True,
                with_vector=False,
            )
            if results:
                header = {**results[0].payload, "score": 0.0, "_is_context": True}
                header_chunks.append(header)
        except Exception:
            pass

    return header_chunks


def get_sources(user_query: str, filters: dict = None, top_k: int = None) -> list[dict]:
    filters = filters or {}
    top_k = top_k or filters.get("top_k") or config.TOP_K
    enriched = enrich_query(user_query)
    vector = embed_query(enriched)

    common = dict(
        query_vector=vector,
        category=filters.get("category"),
        court=filters.get("court"),
        year_from=filters.get("year_from"),
        year_to=filters.get("year_to"),
    )

    # If user explicitly picked a source_type filter, honour it exactly
    if filters.get("source_type"):
        return search(top_k=top_k, source_type=filters["source_type"], **common)

    # Balanced retrieval: real docs first, then top up with Q&A (capped)
    real_docs = search(top_k=top_k, exclude_types=["qa"], **common)
    qa_docs = search(top_k=MAX_QA_RESULTS, source_type="qa", **common)

    # Merge, deduplicate by chunk text prefix, sort by score
    seen: set[str] = set()
    merged: list[dict] = []
    for chunk in sorted(real_docs + qa_docs, key=lambda x: x["score"], reverse=True):
        key = chunk.get("chunk_text", "")[:80]
        if key not in seen:
            seen.add(key)
            merged.append(chunk)

    result = merged[:top_k]

    # Append header chunks for SC judgements (chunk_index=0) as bonus context
    headers = _fetch_judgement_headers(result)
    for h in headers:
        key = h.get("chunk_text", "")[:80]
        if key not in seen:
            seen.add(key)
            result.append(h)

    return result


def stream_answer(user_query: str, chunks: list[dict], history: list[dict] = None):
    enriched = enrich_query(user_query)
    yield from stream_response(enriched, chunks, history)
