import streamlit as st

CATEGORY_EMOJI = {
    "criminal": "🔴",
    "civil": "🔵",
    "constitutional": "🟢",
    "property": "🟡",
    "family": "🟣",
}

TYPE_LABELS = {
    "act": "Act / Statute",
    "judgement": "Court Judgement",
    "qa": "Legal Q&A",
    "pdf": "Legal Document",
    "fir": "FIR / Case Record",
    "ipc": "IPC Section",
    "article": "Legal Article",
}


def render_sources(chunks: list[dict]):
    for i, chunk in enumerate(chunks, 1):
        score = chunk.get("score", 0)
        source_name = chunk.get("source_name", "Legal Document")
        section_title = chunk.get("section_title") or chunk.get("section") or ""
        source_type = chunk.get("source_type", "")

        label = f"[{i}] {source_name}"
        if section_title:
            label += f"  —  {section_title}"

        with st.expander(label, expanded=(i == 1)):
            col1, col2 = st.columns(2)

            with col1:
                cat = chunk.get("category", "")
                emoji = CATEGORY_EMOJI.get(cat, "⚫")
                type_label = TYPE_LABELS.get(source_type, source_type.capitalize() if source_type else "Unknown")
                st.markdown(f"{emoji} **{cat.capitalize()}** &nbsp;·&nbsp; *{type_label}*")

                if chunk.get("year"):
                    st.caption(f"Year: {chunk['year']}")
                if chunk.get("old_code_ref"):
                    st.caption(f"Replaces: {chunk['old_code_ref']}")

            with col2:
                if chunk.get("court"):
                    st.markdown(f"🏛 {chunk['court']}")
                case = chunk.get("case_name", "") or ""
                if case and case != source_name and "/" not in case:
                    st.markdown(f"📋 {case[:60]}")
                if chunk.get("citation"):
                    st.caption(f"📎 {chunk['citation']}")
                if chunk.get("chunk_index") is not None and chunk.get("total_chunks"):
                    st.caption(f"Chunk {chunk['chunk_index']+1} of {chunk['total_chunks']}")

            st.caption(f"Relevance score: {score:.3f}")
            st.divider()

            text = chunk.get("chunk_text", "")
            st.markdown(
                f"<div style='background:rgba(201,168,76,0.08);border-left:3px solid #c9a84c;"
                f"padding:10px 14px;border-radius:4px;font-size:14px;line-height:1.75'>"
                f"{text[:700]}{'...' if len(text) > 700 else ''}"
                f"</div>",
                unsafe_allow_html=True,
            )
