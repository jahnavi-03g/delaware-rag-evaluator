import os
import argparse
import pandas as pd
from dotenv import load_dotenv
from datasets import Dataset

from llama_index.core import StorageContext, load_index_from_storage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.google_genai import GoogleGenAI

from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from ragas.llms import LlamaIndexLLMWrapper

load_dotenv()

PERSIST_DIR = "storage"
EVAL_CSV = "data/eval.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--i", type=int, default=0, help="Row index in eval.csv (0-based)")
    parser.add_argument("--top_k", type=int, default=5, help="Retriever similarity_top_k")
    args = parser.parse_args()

    # IMPORTANT: must match ingest embedding model
    embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")

    storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
    index = load_index_from_storage(storage_context, embed_model=embed_model)

    MODEL_NAME = "models/gemini-flash-lite-latest"  # quota-friendly alias
    print("✅ Using model:", MODEL_NAME)

    llm = GoogleGenAI(
        model=MODEL_NAME,
        api_key=os.getenv("GOOGLE_API_KEY"),
    )

    # reduce extra LLM calls
    query_engine = index.as_query_engine(
        llm=llm,
        similarity_top_k=args.top_k,
        response_mode="compact",
    )

    df = pd.read_csv(EVAL_CSV)
    row = df.iloc[args.i]
    question = str(row["question"])
    ground_truth = str(row["ground_truth"])

    print(f"\n🔎 Evaluating row {args.i}")
    print(f"Q: {question}")
    print(f"GT: {ground_truth}\n")

    resp = query_engine.query(question)
    contexts = [sn.node.text for sn in resp.source_nodes]

    print("🧠 Model Answer:\n", resp.response, "\n")
    print("📚 Retrieved contexts:", len(contexts))

    ds = Dataset.from_list([{
        "question": question,
        "answer": resp.response,
        "contexts": contexts,
        "ground_truth": ground_truth,
    }])

    judge_llm = LlamaIndexLLMWrapper(llm)

    # NOTE: in ragas==0.1.21 these are already metric objects (no parentheses!)
    results = evaluate(
        ds,
        metrics=[faithfulness],
        llm=judge_llm,
    )

    print("\n📊 RAGAS RESULTS (single sample)")
    print(results)

if __name__ == "__main__":
    main()
