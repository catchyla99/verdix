from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, Range, ScrollRequest
import config

_client: QdrantClient = None


def get_client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY)
    return _client


def search(
    query_vector: list[float],
    top_k: int = None,
    category: str = None,
    court: str = None,
    source_type: str = None,
    year_from: int = None,
    year_to: int = None,
    exclude_types: list[str] = None,
) -> list[dict]:
    top_k = top_k or config.TOP_K
    client = get_client()

    must_conditions = []
    must_not_conditions = []

    if category:
        must_conditions.append(FieldCondition(key="category", match=MatchValue(value=category)))
    if court:
        must_conditions.append(FieldCondition(key="court", match=MatchValue(value=court)))
    if source_type:
        must_conditions.append(FieldCondition(key="source_type", match=MatchValue(value=source_type)))
    if year_from or year_to:
        must_conditions.append(FieldCondition(
            key="year",
            range=Range(gte=year_from or 1900, lte=year_to or 2030)
        ))
    if exclude_types:
        for t in exclude_types:
            must_not_conditions.append(FieldCondition(key="source_type", match=MatchValue(value=t)))

    qdrant_filter = None
    if must_conditions or must_not_conditions:
        qdrant_filter = Filter(
            must=must_conditions or None,
            must_not=must_not_conditions or None,
        )

    results = client.query_points(
        collection_name=config.COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True,
        query_filter=qdrant_filter,
    )

    return [{"score": round(r.score, 3), **r.payload} for r in results.points]


def get_full_document(source_name: str, case_name: str = None, limit: int = 300) -> list[dict]:
    """Fetch all chunks for a document sorted by chunk_index — used for full doc download."""
    client = get_client()

    must = [FieldCondition(key="source_name", match=MatchValue(value=source_name))]
    if case_name and case_name != source_name:
        must.append(FieldCondition(key="case_name", match=MatchValue(value=case_name)))

    all_chunks = []
    offset = None

    while True:
        results, offset = client.scroll(
            collection_name=config.COLLECTION_NAME,
            scroll_filter=Filter(must=must),
            limit=100,
            offset=offset,
            with_payload=True,
        )
        all_chunks.extend([r.payload for r in results])
        if offset is None or len(all_chunks) >= limit:
            break

    return sorted(all_chunks[:limit], key=lambda x: x.get("chunk_index", 0))
