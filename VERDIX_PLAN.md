# Verdix — Full Rebuild Plan

**Project:** AI-powered Indian legal chatbot — B.Tech Final Year Project (ICT-452, GGSIPU)  
**Goal:** Publicly hosted, showcaseable legal RAG chatbot with document viewer  
**Author:** Sumiran  
**Plan Date:** 2026-06-02  

---

## What We're Building

A RAG-based legal chatbot specifically for Indian law. Users ask legal questions in plain English (or Hindi), get grounded answers with citations, and can view/download the exact source documents retrieved. This is not a generic chatbot — it's backed by real Indian legal datasets (SC judgements, IPC/BNS, Constitution, all Indian Acts).

**What makes it stand out:**
- Source document viewer: see exactly which law/judgement was used
- Hybrid BM25 + semantic search (exact section numbers + meaning)
- IPC→BNS / CrPC→BNSS code mapping (post-2023 Indian law reform)
- Streaming responses
- Metadata filters (court, year, law category)
- Legal category auto-detection

---

## Final Tech Stack (All Free Tier, Verified)

| Layer | Tool | Why | Free Tier Limit |
|---|---|---|---|
| UI + Hosting | HuggingFace Spaces (Streamlit) | 16GB RAM free, ML-native, public URL | 16GB RAM, CPU only |
| Embedding Model | `BAAI/bge-base-en-v1.5` | Best free retrieval model, beats MiniLM significantly | Runs on CPU, ~1.3GB RAM |
| Vector DB | Qdrant Cloud | Stores vectors + chunk text + metadata in one place. No persistent storage issues on HF. | 1GB free (~350MB for 100k chunks) |
| LLM | OpenRouter free models | `google/gemma-2-9b-it:free` primary, `meta-llama/llama-3.1-8b-instruct:free` fallback | ~20 req/min |
| PDF Storage | HuggingFace Dataset Repo | Store original PDFs for download feature, large free storage | Free for public datasets |
| Uptime | UptimeRobot | Pings HF Space every 5 min to prevent sleep | Free |

**What we dropped vs original:**
- MongoDB Atlas → not needed, Qdrant stores payload too
- FAISS → replaced by Qdrant Cloud (no file management, cloud-native)
- ChromaDB → dropped (HF Spaces has no writable persistent storage, LFS limits)
- Firebase → was already abandoned, confirmed dropped

---

## Architecture Diagram

```
User (Browser)
     │
     ▼
HuggingFace Spaces — Streamlit app
     │
     ├─► [1] Embed user query
     │        BAAI/bge-base-en-v1.5 (CPU, cached in memory)
     │
     ├─► [2] Hybrid Search
     │        Qdrant Cloud
     │        - Dense search (BGE vectors, semantic)
     │        - Sparse search (BM25, keyword/exact match)
     │        Returns: top-N chunks + metadata
     │
     ├─► [3] LLM Generation (streaming)
     │        OpenRouter API
     │        Primary: gemma-2-9b-it:free
     │        Fallback: llama-3.1-8b-instruct:free
     │
     └─► [4] Document Viewer
              HuggingFace Dataset Repo
              - Show chunk excerpt inline
              - Download original PDF button
              - Link to Indian Kanoon (if SC judgement)

UptimeRobot pings /health every 5 min → Space never sleeps
```

---

## Qdrant Document Schema (Payload per chunk)

```json
{
  "chunk_id": "uuid",
  "chunk_text": "The punishment for murder under Section 103 of BNS...",
  "source_type": "act | judgement | fir | article",
  "source_name": "Bharatiya Nyaya Sanhita 2023",
  "section": "Section 103",
  "old_code_ref": "IPC Section 302",
  "court": "Parliament | Supreme Court | High Court | null",
  "date": "2023-12-25",
  "year": 2023,
  "category": "criminal | civil | constitutional | property | family",
  "case_name": "State v. Sharma (2021) | null",
  "citation": "2021 SCC 234 | null",
  "indiankanoon_url": "https://... | null",
  "hf_pdf_path": "datasets/verdix-legal-docs/sc_2021_sharma.pdf | null",
  "chunk_index": 3,
  "total_chunks": 12
}
```

---

## Datasets — Collection Plan

### Priority 1: OpenNyAI (HuggingFace, ready to use)
- `opennyai/ILDC_multi` — 35k Indian Supreme Court cases with judgements
- `opennyai/legal_summarization` — SC cases with summaries
- `opennyai/ILSI` — Indian legal semantic information
- Access: `datasets.load_dataset("opennyai/ILDC_multi")`

### Priority 2: Indian Acts (official, scrape)
- Source: `https://legislative.gov.in/acts-of-parliament-from-the-year`
- All Indian Acts as PDFs — BNS, BNSS, BSA, Constitution, CPC, CrPC, Companies Act, etc.
- ~500+ acts available for free download
- Script: download PDFs → extract text with PyMuPDF → chunk → embed

### Priority 3: Indian Kanoon API
- Register at `indiankanoon.org` for free API access
- Structured access to SC + HC judgements with metadata (citation, date, court, bench)
- Use for supplementing OpenNyAI datasets with more recent cases

### Priority 4: Existing Kaggle datasets (already have)
- IPC sections dataset (1800+ sections)
- FIR cases dataset (445 docs)
- Combined embeddings (3500+ docs)
- These need to be re-embedded with BGE (not MiniLM)

### Target Dataset Size
- ~50k-100k chunks after processing
- Estimated embedding time locally: 2-4 hours for 100k chunks on CPU (~100 chunks/sec with BGE)
- Qdrant upload: 1-2 hours

---

## Project Structure (Clean Rebuild)

```
verdix/
├── app.py                          ← Streamlit entry point
├── config.py                       ← All settings from env vars
├── requirements.txt
├── .env.example
├── .gitignore
│
├── rag/
│   ├── __init__.py
│   ├── pipeline.py                 ← Main RAG orchestrator
│   ├── retriever.py                ← Qdrant hybrid search
│   ├── generator.py                ← OpenRouter streaming LLM calls
│   ├── embedder.py                 ← BGE embedding wrapper
│   └── code_mapper.py              ← IPC→BNS / CrPC→BNSS mapping
│
├── data/
│   ├── ingestion/
│   │   ├── opennyai_loader.py      ← Load OpenNyAI HF datasets
│   │   ├── acts_scraper.py         ← Scrape legislative.gov.in
│   │   ├── indiankanoon_loader.py  ← Indian Kanoon API client
│   │   └── kaggle_loader.py        ← Process existing Kaggle data
│   ├── processing/
│   │   ├── chunker.py              ← Semantic chunking
│   │   ├── cleaner.py              ← Text cleaning + normalization
│   │   └── metadata_extractor.py  ← Extract section/case metadata
│   └── upload/
│       ├── qdrant_uploader.py      ← Batch upload to Qdrant Cloud
│       └── hf_uploader.py         ← Upload PDFs to HF Dataset repo
│
├── ui/
│   ├── components/
│   │   ├── chat.py                 ← Chat message components
│   │   ├── source_viewer.py        ← Document viewer + download
│   │   ├── filters.py              ← Sidebar filters (court, year, category)
│   │   └── feedback.py            ← 👍/👎 buttons
│   └── styles.py                  ← Custom CSS
│
└── scripts/
    ├── run_ingestion.py            ← One-time: run full data pipeline
    ├── verify_qdrant.py            ← Check vector counts + sample search
    └── benchmark.py               ← Performance testing
```

---

## Implementation Phases

### Phase 1: Data Pipeline (Days 1-2)
**Goal:** Get real Indian legal data vectorized and in Qdrant Cloud

**Tasks:**
1. Set up Qdrant Cloud account → create collection with hybrid search config (dense 768-dim + sparse BM25)
2. Load OpenNyAI datasets from HuggingFace → clean → semantic chunk (500 tokens, 50 overlap)
3. Scrape legislative.gov.in → download key acts as PDF → extract text with PyMuPDF
4. Re-process existing Kaggle datasets (IPC, FIR)
5. Run BGE embedding on all chunks
6. Batch upload to Qdrant with full metadata payload
7. Upload original PDFs to HF Dataset repo (`sumiran/verdix-legal-docs`)
8. Verify: run 10 sample queries, check top-5 results quality

**Done when:** Qdrant has 50k+ chunks, sample queries return relevant results

### Phase 2: RAG Backend (Day 3)
**Goal:** Clean, modular RAG pipeline that actually works

**Tasks:**
1. `embedder.py` — BGE wrapper with `st.cache_resource` so model loads once
2. `retriever.py` — Qdrant hybrid search (dense + sparse), returns top-N chunks with full payload
3. `generator.py` — OpenRouter streaming call with primary/fallback model logic
4. `pipeline.py` — Orchestrates: embed → retrieve → build prompt → stream generate
5. `code_mapper.py` — Port existing IPC→BNS mapping from old rag_pipeline.py
6. `config.py` — All API keys / URLs from env vars, never hardcoded

**Prompt template:**
```
You are Verdix, an Indian legal assistant. Answer based ONLY on the provided legal documents.
Always cite the specific section, act, or case you're referencing.
If the documents don't contain enough information, say so clearly.
Map old Indian legal codes to new ones when relevant (IPC→BNS, CrPC→BNSS, IEA→BSA).

Context documents:
{retrieved_chunks}

User question: {query}

Answer:
```

**Done when:** `python -c "from rag.pipeline import query; print(query('What is the punishment for murder?'))"` returns streamed, cited answer

### Phase 3: Streamlit UI (Days 4-5)
**Goal:** Clean, professional-looking chat UI with document viewer

**Features to build:**
1. Chat interface with streaming (use `st.write_stream`)
2. Source document panel — expandable cards per retrieved chunk showing:
   - Source name + section
   - Chunk excerpt (highlighted relevant part)
   - Court + date badge
   - Download PDF button (`st.download_button`)
   - Indian Kanoon link (if available)
3. Sidebar filters: law category (criminal/civil/constitutional/property/family), court type, year range
4. Suggested starter questions (shown when chat is empty)
5. Legal disclaimer banner
6. 👍/👎 feedback buttons per response (log to file)
7. Model selector (Gemma vs Llama) in sidebar
8. `/health` endpoint for UptimeRobot ping

**Done when:** Full chat flow works locally including streaming + source viewer

### Phase 4: Deploy (Day 6)
**Goal:** Live on the internet, never sleeping

**Steps:**
1. Create HuggingFace Space (Streamlit SDK)
2. Push code to HF Space repo (or link GitHub repo)
3. Add secrets in HF Space settings: `QDRANT_URL`, `QDRANT_API_KEY`, `OPENROUTER_API_KEY`
4. Verify cold start: model loads, Qdrant connects, sample query works
5. Set up UptimeRobot: monitor Space URL every 5 minutes (free account)
6. Test document download + PDF viewer from HF Dataset repo

**Done when:** Public URL works, never sleeps, end-to-end query → answer → source view works

---

## Key Technical Decisions

| Decision | Choice | Reasoning |
|---|---|---|
| Vector DB | Qdrant Cloud | Persistent, cloud-native, hybrid search, 1GB free is enough |
| Embedding | BGE-base-en-v1.5 | Best free retrieval benchmark scores, fits in 16GB RAM |
| No MongoDB | Qdrant payload | Eliminates one data store, payload stores everything we need |
| No ChromaDB | Qdrant | HF Spaces has no writable persistent storage, ChromaDB breaks |
| Streaming | OpenRouter streaming API | 7.7s blank wait → tokens appear immediately, much better UX |
| UptimeRobot | Free ping service | Prevents HF Space sleep, keeps showcase always live |
| Pre-vectorize | Local one-time job | Never run embedding at startup on HF Spaces (too slow) |

---

## Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| OpenRouter free model down during showcase | Medium | High | Fallback model in code, show clear error message |
| Qdrant Cloud 1GB fills up | Low | Medium | We're at ~350MB for 100k chunks, have headroom |
| HF Space cold start during demo | Medium | Medium | UptimeRobot prevents sleep; show loading spinner |
| BGE model slow on CPU | Low | Low | Query embedding is ~0.3s, acceptable |
| legislative.gov.in scraping blocked | Low | Low | Fall back to manual PDF downloads + PyMuPDF |
| OpenNyAI dataset quality issues | Low | Medium | Sample and verify during Phase 1 |

---

## Environment Variables Required

```env
QDRANT_URL=https://xxx.qdrant.io
QDRANT_API_KEY=your_key
OPENROUTER_API_KEY=your_key
HF_TOKEN=your_token              # For reading private HF dataset if needed
COLLECTION_NAME=verdix_legal
TOP_K=5                          # Number of chunks to retrieve
PRIMARY_MODEL=google/gemma-2-9b-it:free
FALLBACK_MODEL=meta-llama/llama-3.1-8b-instruct:free
```

---

## Out of Scope (for now)

- Mobile app
- Voice input
- Hindi language queries (can add bge-m3 later as an upgrade)
- User authentication / saved chat history
- Admin dashboard
- Production-grade rate limiting
