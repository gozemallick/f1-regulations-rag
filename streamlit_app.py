from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from scripts.answer_generation import generate_answer, rewrite_query_with_openai
from scripts.hybrid_retrieval import HybridRegulationRetriever


load_dotenv(Path(__file__).resolve().parent / ".env", override=True)

INDEX_DIR = Path("output/rag_index")


@st.cache_resource(show_spinner=False)
def load_retriever(use_reranker: bool, reranker_model: str) -> HybridRegulationRetriever:
    return HybridRegulationRetriever(
        INDEX_DIR,
        rewrite_fn=rewrite_query_with_openai,
        reranker_model=reranker_model if use_reranker else None,
    )


st.set_page_config(page_title="FIA 2026 F1 Regulations RAG", layout="wide")
st.title("FIA 2026 F1 Regulations RAG")

with st.sidebar:
    section_filter = st.selectbox("Section filter", ["All", "A", "B", "C", "D", "E", "F"])
    retrieval_mode = st.selectbox("Retrieval mode", ["Hybrid", "BM25", "Dense", "Hybrid + Reranker"])
    final_top_k = st.slider("Final parent chunks", min_value=5, max_value=8, value=6)
    show_scores = st.checkbox("Show retrieval scores and ranks", value=True)
    show_chunks = st.checkbox("Show retrieved chunks and citations", value=True)
    use_query_rewrite = st.checkbox("Rewrite query with GPT", value=False)
    answer_model = st.text_input("OpenAI answer model", value=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
    reranker_model = st.text_input("Reranker model", value="BAAI/bge-reranker-base")

question = st.text_area("Ask a question", placeholder="What are the parc ferme rules?", height=100)
ask = st.button("Ask", type="primary", disabled=not question.strip())

if ask:
    use_reranker = retrieval_mode == "Hybrid + Reranker"
    try:
        with st.spinner("Retrieving relevant regulation context..."):
            retriever = load_retriever(use_reranker, reranker_model)
            retrieval = retriever.retrieve(
                question,
                retrieval_mode=retrieval_mode.lower(),
                section_filter=section_filter,
                route_sections=section_filter == "All",
                use_query_rewrite=use_query_rewrite,
                use_reranker=use_reranker,
                final_top_k=final_top_k,
            )

        with st.spinner("Generating grounded answer with OpenAI GPT..."):
            generation = generate_answer(question, retrieval["parent_context"], model=answer_model.strip() or None)

        st.subheader("Answer")
        st.markdown(generation["answer"])

        st.subheader("Retrieval Summary")
        cols = st.columns(4)
        cols[0].metric("Mode", retrieval_mode)
        cols[1].metric("Sections", ", ".join(retrieval["routed_sections"]) or "All")
        cols[2].metric("BM25 hits", len(retrieval["bm25_hits"]))
        cols[3].metric("Dense hits", len(retrieval["dense_hits"]))

        if retrieval["retrieval_query"] != retrieval["normalized_query"]:
            st.caption(f"Retrieval query: {retrieval['retrieval_query']}")

        if show_chunks:
            st.subheader("Retrieved Parent Chunks")
            for idx, parent in enumerate(retrieval["parent_context"], start=1):
                metadata = parent["metadata"]
                title = (
                    f"[C{idx}] Section {metadata.get('section_code')} | "
                    f"{metadata.get('article_number')} | {metadata.get('sub_article_number') or ''}"
                )
                with st.expander(title, expanded=idx == 1):
                    st.write(f"Source: {metadata.get('source_file')}")
                    st.write(f"Pages: {metadata.get('page_numbers') or metadata.get('page_number')}")
                    if show_scores:
                        st.write(f"Best child: `{parent.get('best_child_id')}`")
                        st.write(f"Score: `{parent.get('score'):.4f}`")
                    st.markdown(parent["text"])

        if show_scores:
            st.subheader("Fused Child Hits")
            st.dataframe(
                [
                    {
                        "rank": hit["rank"],
                        "score": round(hit["score"], 5),
                        "section": hit["metadata"].get("section_code"),
                        "article": hit["metadata"].get("article_number"),
                        "sub_article": hit["metadata"].get("sub_article_number"),
                        "chunk_id": hit["chunk_id"],
                        "parent_id": hit["parent_id"],
                    }
                    for hit in retrieval["fused_child_hits"]
                ],
                use_container_width=True,
            )
    except Exception as exc:
        st.error(str(exc))
