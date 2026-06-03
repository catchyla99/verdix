import streamlit as st

st.set_page_config(
    page_title="Verdix — Indian Legal AI",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a2744 0%, #0f1a35 100%);
}
[data-testid="stSidebar"] * {
    color: #e8eaf0 !important;
}
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label {
    color: #b0b8cc !important;
    font-size: 13px !important;
}
[data-testid="stSidebar"] h2 {
    color: #c9a84c !important;
    font-size: 22px !important;
}
[data-testid="stSidebar"] .stButton button {
    background: rgba(255,255,255,0.08);
    color: #e8eaf0 !important;
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 6px;
}
[data-testid="stSidebar"] .stButton button:hover {
    background: rgba(255,255,255,0.14);
}

/* ── Disclaimer box ── */
.disclaimer-box {
    background: rgba(201, 168, 76, 0.12);
    border: 1px solid #c9a84c;
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 12px;
    color: #c9a84c !important;
    line-height: 1.5;
}

/* ── Starter question buttons ── */
.starter-caption {
    font-size: 13px;
    opacity: 0.6;
    margin-bottom: 6px;
}

/* ── Source expander cards ── */
[data-testid="stExpander"] {
    border: 1px solid rgba(201, 168, 76, 0.3);
    border-radius: 8px;
    margin-bottom: 8px;
}
[data-testid="stExpander"]:hover {
    border-color: rgba(201, 168, 76, 0.6);
}

/* ── Chat messages ── */
[data-testid="stChatMessage"] {
    border-radius: 10px;
    margin-bottom: 4px;
}

/* ── Download button ── */
[data-testid="stDownloadButton"] button {
    font-size: 12px;
    padding: 4px 10px;
}

/* ── Subheaders ── */
h2 { color: #c9a84c; }
</style>
""", unsafe_allow_html=True)

# ── Session state ──────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "sources" not in st.session_state:
    st.session_state.sources = []
if "history" not in st.session_state:
    st.session_state.history = []
if "pending_query" not in st.session_state:
    st.session_state.pending_query = None
if "source_warnings" not in st.session_state:
    st.session_state.source_warnings = []

# ── Load embedding model once (cached for the session) ────────────────────────
@st.cache_resource(show_spinner="Loading legal AI model...")
def load_embedder():
    from rag.embedder import get_model
    return get_model()

load_embedder()

SCORE_WARN = 0.65   # below this → low confidence warning
SCORE_VERY_LOW = 0.50  # below this → very uncertain warning


def _compute_warnings(chunks: list[dict]) -> list[str]:
    if not chunks:
        return []
    warnings = []
    top_score = chunks[0]["score"]
    non_qa = [c for c in chunks if c.get("source_type") != "qa"]
    qa_only = len(non_qa) == 0

    if top_score < SCORE_VERY_LOW:
        warnings.append(
            f"very_low:{top_score:.2f}"
        )
    elif top_score < SCORE_WARN:
        warnings.append(f"low:{top_score:.2f}")

    if qa_only:
        warnings.append("qa_only")

    return warnings


# ── Sidebar ────────────────────────────────────────────────────────────────────
from ui.components.filters import render_filters

with st.sidebar:
    st.markdown("## ⚖️ Verdix")
    st.caption("AI-powered Indian Legal Assistant")
    st.divider()
    filters = render_filters()
    st.divider()
    st.markdown("""
    <div class="disclaimer-box">
    ⚠️ <strong>Disclaimer:</strong> Verdix provides AI-generated legal information
    for educational purposes only. It is not a substitute for professional legal advice.
    Always consult a qualified lawyer for your specific situation.
    </div>
    """, unsafe_allow_html=True)
    st.divider()
    if st.button("🗑 Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.sources = []
        st.session_state.history = []
        st.session_state.source_warnings = []
        st.rerun()

# ── Layout ─────────────────────────────────────────────────────────────────────
from rag.pipeline import get_sources, stream_answer
from ui.components.source_viewer import render_sources

chat_col, source_col = st.columns([3, 2], gap="large")

STARTERS = [
    "What is the punishment for murder under BNS?",
    "What are my rights when arrested?",
    "Explain Article 21 of the Constitution",
    "How to file an FIR?",
    "What is the process for bail?",
    "Explain dowry death under BNS Section 80",
]

with chat_col:
    st.subheader("Chat")

    # Show starter questions when chat is empty
    if not st.session_state.messages:
        st.markdown('<p class="starter-caption">Try asking one of these:</p>', unsafe_allow_html=True)
        cols = st.columns(2)
        for i, q in enumerate(STARTERS):
            if cols[i % 2].button(q, key=f"s{i}", use_container_width=True):
                st.session_state.pending_query = q
                st.rerun()

    # Render existing chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Pick up pending query from starter buttons or chat input
    user_input = st.chat_input("Ask a legal question...") or st.session_state.pending_query
    if st.session_state.pending_query:
        st.session_state.pending_query = None

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Searching legal database..."):
                try:
                    chunks = get_sources(user_input, filters=filters)
                    st.session_state.sources = chunks
                    st.session_state.source_warnings = _compute_warnings(chunks)
                except Exception as e:
                    st.error(f"Could not connect to legal database: {e}")
                    st.stop()

            if not chunks:
                response = (
                    "I couldn't find relevant documents in my legal database for this query. "
                    "Please try rephrasing, or consult a qualified lawyer."
                )
                st.markdown(response)
            else:
                response = st.write_stream(
                    stream_answer(user_input, chunks, st.session_state.history)
                )

        st.session_state.messages.append({"role": "assistant", "content": response})
        st.session_state.history.extend([
            {"role": "user", "content": user_input},
            {"role": "assistant", "content": response},
        ])
        st.rerun()

with source_col:
    count = len(st.session_state.sources)
    st.subheader(f"Sources ({count})")

    for w in st.session_state.source_warnings:
        if w.startswith("very_low:"):
            score = w.split(":")[1]
            st.error(
                f"Very low confidence (top score: {score}). "
                "The database likely has little relevant information on this query. "
                "Treat this answer with caution."
            )
        elif w.startswith("low:"):
            score = w.split(":")[1]
            st.warning(
                f"Low confidence match (top score: {score}). "
                "Results may not be highly relevant — verify with a lawyer."
            )
        elif w == "qa_only":
            st.info(
                "All sources are Q&A pairs. No primary legal texts (acts/statutes) "
                "were matched. The answer is based on secondary Q&A data only."
            )

    if st.session_state.sources:
        render_sources(st.session_state.sources)
    else:
        st.markdown(
            '<p class="starter-caption">Relevant legal documents will appear '
            "here after you ask a question.</p>",
            unsafe_allow_html=True,
        )
