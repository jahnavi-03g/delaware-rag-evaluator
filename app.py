import os
import streamlit as st
from dotenv import load_dotenv

from llama_index.core import StorageContext, load_index_from_storage
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.retrievers import VectorIndexRetriever

load_dotenv()

PERSIST_DIR = "storage"

st.set_page_config(page_title="RAG Evaluator (Retrieval UI)", layout="wide")
st.title("📄 RAG Evaluator — Retrieval UI")
st.caption("Uses your existing LlamaIndex vector index in ./storage. Shows top retrieved chunks + sources.")

if not os.path.exists(PERSIST_DIR):
    st.error("❌ storage/ not found. Build the index first (run ingest.py) and make sure storage/ is committed to the repo.")
    st.stop()

@st.cache_resource
def load_index():
    storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
    return load_index_from_storage(storage_context)

index = load_index()

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("top_k (number of chunks)", min_value=3, max_value=20, value=10, step=1)
    st.write("Tip: Higher top_k improves recall, lower improves precision/latency.")

query = st.text_input("Ask a question", placeholder="e.g., Who is listed as State Treasurer as of June 30, 2024?")

if st.button("Retrieve", type="primary", disabled=not query.strip()):
    retriever = VectorIndexRetriever(index=index, similarity_top_k=top_k)

    # Retrieval-only: we won’t synthesize an LLM answer; we just show contexts.
    nodes = retriever.retrieve(query)

    st.subheader("📚 Retrieved contexts")
    st.write(f"Found **{len(nodes)}** chunks.")

    for i, n in enumerate(nodes, start=1):
        md = n.node.metadata or {}
        source = md.get("file_name") or md.get("source") or "Unknown source"
        score = n.score

        with st.expander(f"Rank {i} | Source: {source} | score: {score:.3f}", expanded=(i <= 3)):
            st.write(n.node.get_text())
            st.json(md)

    st.success("✅ Retrieval complete (no LLM calls).")
