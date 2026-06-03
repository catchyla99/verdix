import streamlit as st


def render_filters() -> dict:
    st.subheader("Filters")

    source_type = st.selectbox(
        "Source Type",
        options=["All", "act", "judgement"],
        format_func=lambda x: {"All": "All Sources", "act": "Acts & Statutes", "judgement": "Court Judgements"}.get(x, x),
    )

    category = st.selectbox(
        "Law Category",
        options=["All", "criminal", "civil", "constitutional", "property", "family"],
        format_func=lambda x: x.capitalize() if x != "All" else "All Categories",
    )

    top_k = st.slider("Sources to retrieve", min_value=3, max_value=15, value=8)

    return {
        "source_type": None if source_type == "All" else source_type,
        "category": None if category == "All" else category,
        "court": None,
        "year_from": None,
        "year_to": None,
        "top_k": top_k,
    }
