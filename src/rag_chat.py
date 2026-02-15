import os
from dotenv import load_dotenv

from llama_index.core import StorageContext, load_index_from_storage
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

load_dotenv()

PERSIST_DIR = "storage"

def main():
    # 🔥 Recreate embedding model (same as ingest)
    embed_model = HuggingFaceEmbedding(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
    index = load_index_from_storage(
        storage_context,
        embed_model=embed_model   # 🔥 THIS LINE FIXES EVERYTHING
    )

    llm = GoogleGenAI(
        model="models/gemini-2.0-flash-lite",
        api_key=os.getenv("GOOGLE_API_KEY"),
    )

    query_engine = index.as_query_engine(
    llm=llm,
    similarity_top_k=5,
    response_mode="compact"   # <— fewer LLM calls than refine
    )


    while True:
        q = input("\nAsk a question (or 'exit'): ").strip()
        if q.lower() == "exit":
            break

        resp = query_engine.query(q)

        print("\n--- Answer ---")
        print(resp.response)

if __name__ == "__main__":
    main()
