import argparse
import re
import pandas as pd
from datasets import Dataset  # not required; keeping optional if you want later

from llama_index.core import StorageContext, load_index_from_storage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

PERSIST_DIR = "storage"
EVAL_CSV = "data/eval.csv"


def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_keywords(ground_truth: str):
    """
    Build a small keyword set from ground truth:
    - remove short words
    - remove punctuation
    - keep informative tokens
    """
    gt = normalize(ground_truth)
    gt = re.sub(r"[^a-z0-9\s\.\-\$]", " ", gt)
    tokens = [t for t in gt.split() if len(t) >= 4]  # >=4 chars reduces noise
    # remove super common words
    stop = {
        "this", "that", "with", "from", "were", "was", "have", "has", "been",
        "approximately", "reported", "total", "year", "fiscal", "state", "delaware"
    }
    tokens = [t for t in tokens if t not in stop]
    return set(tokens)


def chunk_relevance_score(chunk_text: str, gt_keywords: set):
    """
    Score a retrieved chunk by how many ground-truth keywords appear in it.
    Returns: (matches, score0to1)
    """
    chunk = normalize(chunk_text)
    matches = [kw for kw in gt_keywords if kw in chunk]
    score = len(matches) / max(1, len(gt_keywords))
    return matches, score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--i", type=int, default=0, help="Row index in eval.csv (0-based)")
    parser.add_argument("--top_k", type=int, default=5, help="Retriever similarity_top_k")
    parser.add_argument("--min_match", type=int, default=2, help="Min keyword matches to count a chunk as relevant")
    args = parser.parse_args()

    # IMPORTANT: must match the embedding model you used at ingest time
    embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")

    storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
    index = load_index_from_storage(storage_context, embed_model=embed_model)

    # Retriever only (no LLM synthesis)
    retriever = index.as_retriever(similarity_top_k=args.top_k)

    df = pd.read_csv(EVAL_CSV)
    row = df.iloc[args.i]
    question = str(row["question"])
    ground_truth = str(row["ground_truth"])

    print(f"\n🔎 Retrieval-only eval row {args.i}")
    print(f"Q : {question}")
    print(f"GT: {ground_truth}\n")

    gt_norm = normalize(ground_truth)
    gt_keywords = tokenize_keywords(ground_truth)

    nodes = retriever.retrieve(question)

    # Analyze retrieved chunks
    relevant_chunks = 0
    any_exact_gt = False
    best_score = 0.0
    best_chunk_preview = None
    best_matches = []

    print(f"📚 Retrieved contexts: {len(nodes)}\n")

    for rank, sn in enumerate(nodes, start=1):
        text = sn.node.text or ""
        meta = sn.node.metadata or {}
        file_name = meta.get("file_name") or meta.get("file_path") or "unknown"
        score = getattr(sn, "score", None)

        # Exact substring check (works best for names / exact numbers present in GT)
        exact_hit = normalize(text).find(gt_norm) != -1
        if exact_hit:
            any_exact_gt = True

        matches, kw_score = chunk_relevance_score(text, gt_keywords)
        if len(matches) >= args.min_match:
            relevant_chunks += 1

        if kw_score > best_score:
            best_score = kw_score
            best_matches = matches
            best_chunk_preview = (text[:450] + "…") if len(text) > 450 else text

        print(f"--- Rank {rank} ---")
        print(f"Source: {file_name}")
        if score is not None:
            print(f"Vector similarity score: {score}")
        print(f"Keyword matches ({len(matches)}): {matches[:12]}")
        print()

    # Metrics
    hit_at_k = 1.0 if relevant_chunks > 0 else 0.0
    exact_gt_hit = 1.0 if any_exact_gt else 0.0
    precision_at_k = relevant_chunks / max(1, len(nodes))

    print("📊 RETRIEVAL-ONLY METRICS")
    print(f"hit@{args.top_k} (keyword-based): {hit_at_k:.3f}")
    print(f"exact_gt_hit@{args.top_k}:        {exact_gt_hit:.3f}")
    print(f"precision@{args.top_k}:           {precision_at_k:.3f}")
    print(f"best_keyword_coverage:            {best_score:.3f}")
    print(f"best_matches_count:               {len(best_matches)} / {len(gt_keywords)}")

    if best_chunk_preview:
        print("\n🏆 Best matching chunk preview:")
        print(best_chunk_preview)


if __name__ == "__main__":
    main()
