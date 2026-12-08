from pathlib import Path
import streamlit as st
from indexer import build_index
from rag_engine import ScholarshipRAGEngine

st.set_page_config(page_title="Scholarship & HAT Assistant", layout="centered")
st.title("Scholarship & HEC HAT Assistant")
st.caption("Answers grounded in your HEC HAT and Stipendium Hungaricum documents")

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Retrieved passages (top_k)", min_value=2, max_value=8, value=5)
    if st.button("Rebuild Index from docs/"):
        with st.spinner("Re-indexing documents..."):
            build_index()
            st.cache_resource.clear()
        st.success("Index updated.")
        st.rerun()


@st.cache_resource
def get_engine() -> ScholarshipRAGEngine:
    if not Path("chunks.json").exists() or not Path("index_cache.npz").exists():
        build_index()
    return ScholarshipRAGEngine()


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander("View sources"):
        for idx, src in enumerate(sources, start=1):
            st.markdown(
                f"**[{idx}]** `{src['source_file']}` — Page {src['page']} "
                f"(relevance: {src['score']:.2f})  \n"
                f"Source: {src['url']} | Saved: {src['saved_date']}"
            )


if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_sources(msg.get("sources", []))

prompt = st.chat_input("Ask about HEC HAT sample papers or Stipendium Hungaricum...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Checking documents..."):
            try:
                engine = get_engine()
                reply, sources = engine.answer(prompt, top_k=top_k)
            except Exception as exc:
                reply = f"Sorry, something went wrong: {exc}"
                sources = []
        st.markdown(reply)
        render_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "sources": sources}
    )
