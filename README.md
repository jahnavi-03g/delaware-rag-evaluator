# Delaware RAG Evaluator

A Retrieval-Augmented Generation (RAG) evaluation tool built for querying and assessing document-based question answering pipelines.

## 📌 Overview

This project implements a RAG pipeline that retrieves relevant context from documents and generates accurate answers using a language model. It includes an evaluation framework to measure retrieval quality and answer correctness.

## ✨ Features

- PDF/document ingestion and chunking
- Vector-based semantic search for context retrieval
- LLM-powered answer generation
- Evaluation metrics for RAG performance
- Streamlit-based interactive UI (`app.py`)

## 🛠️ Tech Stack

- Python
- LangChain / LlamaIndex
- OpenAI / HuggingFace models
- FAISS / ChromaDB (vector store)
- Streamlit

## 🚀 Getting Started

```bash
git clone https://github.com/jahnavi-03g/delaware-rag-evaluator.git
cd delaware-rag-evaluator
pip install -r requirements.txt
streamlit run app.py
```

## 📁 Structure

```
app.py              # Streamlit app entry point
src/                # Core RAG pipeline logic
data/               # Sample documents for testing
requirements.txt    # Python dependencies
```
