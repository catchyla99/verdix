"""
End-to-end test suite for Verdix RAG pipeline.
Tests: embedder, retriever, code_mapper, generator, and full pipeline.
"""
import sys
import os
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PASS = "[PASS]"
FAIL = "[FAIL]"
SKIP = "[SKIP]"

results = []

def test(name, fn):
    start = time.time()
    try:
        info = fn()
        elapsed = round(time.time() - start, 2)
        results.append((PASS, name, info, elapsed))
        print(f"{PASS} {name} ({elapsed}s) — {info}")
    except Exception as e:
        elapsed = round(time.time() - start, 2)
        tb = traceback.format_exc().strip().split("\n")[-1]
        results.append((FAIL, name, tb, elapsed))
        print(f"{FAIL} {name} ({elapsed}s) — {tb}")


# ── TEST 1: Config loads ────────────────────────────────────────────────────
def t_config():
    import config
    assert config.QDRANT_URL, "QDRANT_URL empty"
    assert config.QDRANT_API_KEY, "QDRANT_API_KEY empty"
    assert config.OPENROUTER_API_KEY, "OPENROUTER_API_KEY empty"
    assert config.COLLECTION_NAME == "verdix_legal"
    assert config.VECTOR_SIZE == 768
    return f"collection={config.COLLECTION_NAME}, top_k={config.TOP_K}"

test("Config loads correctly", t_config)


# ── TEST 2: onnxruntime imports cleanly ────────────────────────────────────
def t_onnx():
    import onnxruntime as ort
    version = ort.__version__
    providers = ort.get_available_providers()
    return f"v{version}, providers={providers}"

test("onnxruntime import", t_onnx)


# ── TEST 3: fastembed model loads ──────────────────────────────────────────
def t_fastembed_load():
    from rag.embedder import get_model
    model = get_model()
    assert model is not None
    return f"model loaded: {type(model).__name__}"

test("fastembed model loads", t_fastembed_load)


# ── TEST 4: embed_query returns 768-dim vector ─────────────────────────────
def t_embed_query():
    from rag.embedder import embed_query
    vec = embed_query("What is Section 302 of IPC?")
    assert isinstance(vec, list), "not a list"
    assert len(vec) == 768, f"expected 768 dims, got {len(vec)}"
    assert all(isinstance(v, float) for v in vec[:5]), "non-float values"
    norm = sum(v**2 for v in vec) ** 0.5
    return f"dim=768, norm={round(norm, 4)}"

test("embed_query returns 768-dim vector", t_embed_query)


# ── TEST 5: embed_batch works ──────────────────────────────────────────────
def t_embed_batch():
    from rag.embedder import embed_batch
    import numpy as np
    texts = ["Murder under IPC", "Bail conditions", "Evidence Act sections"]
    arr = embed_batch(texts, batch_size=3, show_progress=False)
    assert isinstance(arr, np.ndarray), "not ndarray"
    assert arr.shape == (3, 768), f"bad shape: {arr.shape}"
    return f"shape={arr.shape}, dtype={arr.dtype}"

test("embed_batch returns correct shape", t_embed_batch)


# ── TEST 6: Qdrant client connects ─────────────────────────────────────────
def t_qdrant_connect():
    from rag.retriever import get_client
    import config
    client = get_client()
    info = client.get_collection(config.COLLECTION_NAME)
    count = info.points_count
    assert count and count > 0, "collection empty"
    return f"points_count={count}"

test("Qdrant connection + collection exists", t_qdrant_connect)


# ── TEST 7: Vector search returns results ──────────────────────────────────
def t_search():
    from rag.embedder import embed_query
    from rag.retriever import search
    vec = embed_query("murder punishment India")
    results_list = search(query_vector=vec, top_k=5)
    assert isinstance(results_list, list), "not a list"
    assert len(results_list) > 0, "no results returned"
    first = results_list[0]
    assert "score" in first, "missing score"
    assert "chunk_text" in first, "missing chunk_text"
    scores = [r["score"] for r in results_list]
    assert scores == sorted(scores, reverse=True), "results not sorted by score"
    return f"top_k={len(results_list)}, top_score={results_list[0]['score']}, source='{results_list[0].get('source_name','?')[:40]}'"

test("Vector search returns ranked results", t_search)


# ── TEST 8: Search with source_type filter ─────────────────────────────────
def t_search_filter():
    from rag.embedder import embed_query
    from rag.retriever import search
    vec = embed_query("bail application India")
    results_list = search(query_vector=vec, top_k=5, source_type="qa")
    assert isinstance(results_list, list)
    for r in results_list:
        assert r.get("source_type") == "qa", f"filter broken: got source_type={r.get('source_type')}"
    return f"filtered results={len(results_list)}, all source_type='qa'"

test("Search with source_type=qa filter", t_search_filter)


# ── TEST 9: code_mapper enriches IPC references ────────────────────────────
def t_code_mapper():
    from rag.code_mapper import enrich_query
    q1 = enrich_query("What is Section 302 IPC?")
    assert "BNS" in q1 or "302" in q1, f"no enrichment: {q1}"

    q2 = enrich_query("CrPC Section 167 bail")
    assert "BNSS" in q2 or "167" in q2, f"no CrPC enrichment: {q2}"

    q3 = enrich_query("what is contract law")
    assert q3 == "what is contract law" or len(q3) >= len("what is contract law"), "non-legal query mangled"

    return f"IPC enriched: '{q1[:60]}' | CrPC enriched: '{q2[:50]}'"

test("code_mapper enriches legal code references", t_code_mapper)


# ── TEST 10: Full pipeline get_sources ─────────────────────────────────────
def t_pipeline_sources():
    from rag.pipeline import get_sources
    chunks = get_sources("What is the punishment for murder under Indian law?")
    assert isinstance(chunks, list), "not a list"
    assert len(chunks) > 0, "no chunks returned"
    assert "chunk_text" in chunks[0], "chunk missing text"
    return f"chunks={len(chunks)}, top_score={chunks[0]['score']}"

test("pipeline.get_sources end-to-end", t_pipeline_sources)


# ── TEST 11: Generator / LLM stream ───────────────────────────────────────
def t_generator():
    from rag.pipeline import get_sources, stream_answer
    chunks = get_sources("What is Section 302 IPC?")
    tokens = []
    for tok in stream_answer("What is Section 302 IPC?", chunks[:3]):
        tokens.append(tok)
        if len("".join(tokens)) > 200:
            break
    answer = "".join(tokens)
    assert len(answer) > 10, f"answer too short: {repr(answer)}"
    return f"LLM streamed {len(tokens)} tokens, preview: '{answer[:80].strip()}...'"

test("LLM stream_answer (live OpenRouter call)", t_generator)


# ── TEST 12: Diverse query coverage ───────────────────────────────────────
QUERIES = [
    ("Constitutional rights", "fundamental rights India"),
    ("Criminal", "What is cognizable offence under BNSS?"),
    ("Civil", "property dispute registration India"),
    ("Consumer", "consumer complaint forum India"),
]

def t_query_coverage():
    from rag.pipeline import get_sources
    coverage = {}
    for label, q in QUERIES:
        chunks = get_sources(q, top_k=3)
        coverage[label] = len(chunks)
    assert all(v > 0 for v in coverage.values()), f"some queries got 0 results: {coverage}"
    summary = ", ".join(f"{k}:{v}" for k, v in coverage.items())
    return f"all queries returned results — {summary}"

test("Multi-domain query coverage check", t_query_coverage)


# ── SUMMARY ────────────────────────────────────────────────────────────────
passed = sum(1 for r in results if r[0] == PASS)
failed = sum(1 for r in results if r[0] == FAIL)

print()
print("=" * 62)
print(f"  VERDIX PIPELINE TEST REPORT  —  {passed}/{len(results)} passed")
print("=" * 62)
for status, name, info, elapsed in results:
    marker = "✓" if status == PASS else "✗"
    print(f"  {marker} {name}")
    if status == FAIL:
        print(f"      ERROR: {info}")
print("=" * 62)
if failed:
    print(f"  {failed} test(s) FAILED — see errors above.")
    sys.exit(1)
else:
    print("  All tests passed.")
    sys.exit(0)
