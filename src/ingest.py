import os
from dotenv import load_dotenv

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

load_dotenv()

DATA_DIR = "data"
PERSIST_DIR = "storage"

def main():
    docs = SimpleDirectoryReader(DATA_DIR, recursive=True).load_data()

    splitter = SentenceSplitter(chunk_size=1200, chunk_overlap=100)
    nodes = splitter.get_nodes_from_documents(docs)
    print("Chunks:", len(nodes))

    # Local embeddings (no API calls)
    embed_model = HuggingFaceEmbedding(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    index = VectorStoreIndex(nodes, embed_model=embed_model)
    index.storage_context.persist(persist_dir=PERSIST_DIR)
    print(f"✅ Index built + saved to: {PERSIST_DIR}")

if __name__ == "__main__":
    main()
