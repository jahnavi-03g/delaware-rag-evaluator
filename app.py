import os
import re
import gradio as gr

from llama_index.core import StorageContext, load_index_from_storage

# -----------------------------
# Load persisted vector index
# -----------------------------
PERSIST_DIR = "storage"
storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
index = load_index_from_storage(storage_context)

# Utility: small tokenizer for retrieval-only metrics
def _tok(s: str):
    return set(re.findall(r"[a-z0-9]+", (s or "").lower()))

def retrieval_only_metrics(question: str, ground_truth: str, nodes):
    """
    Retrieval-only metrics (no LLM calls):
    - hit@k (keyword-based): did ANY retrieved context contain ANY GT keywords?
    - exact_gt_hit@k: did ANY retrieved context contain the ground truth string?
    - precision@k: avg keyword overlap ratio over retrieved contexts
    - best_keyword_coverage: max fraction of GT keywords found in any single context
    """
    k = len(nodes)
    gt_tokens = _tok(ground_truth)
    if not gt_tokens:
        return {
            "hit@k": 0.0,
            "exact_gt_hit@k": 0.0,
            "precision@k": 0.0,
            "best_keyword_coverage": 0.0,
        }

    any_hit = 0
    any_exact = 0
    coverages = []

    gt_lower = (ground_truth or "").strip().lower()

    for n in nodes:
        text = (n.get_content() or "").lower()
        ctx_tokens = _tok(text)
        overlap = len(gt_tokens.intersection(ctx_tokens))
        coverage = overlap / max(1, len(gt_tokens))
        coverages.append(coverage)

        if overlap > 0:
            any_hit = 1
        if gt_lower and gt_lower in text:
            any_exact = 1

    precision_at_k = sum(coverages) / max(1, k)
    best_cov = max(coverages) if coverages else 0.0

    return {
        "hit@k": float(any_hit),
        "exact_gt_hit@k": float(any_exact),
        "precision@k": float(precision_at_k),
        "best_keyword_coverage": float(best_cov),
    }

def format_contexts(nodes):
    blocks = []
    for i, n in enumerate(nodes, start=1):
        meta = n.metadata or {}
        src = meta.get("file_name") or meta.get("source") or "unknown"
        score = meta.get("similarity")  # might not exist
        header = f"### Rank {i} — Source: `{src}`"
        if score is not None:
            header += f" (score: {score:.4f})"
        blocks.append(header + "\n\n" + (n.get_content() or "").strip())
    return "\n\n---\n\n".join(blocks) if blocks else "No contexts retrieved."

# -----------------------------
# Main RAG function
# -----------------------------
def rag_answer(question, top_k, show_metrics, ground_truth):
    if not question or not question.strip():
        return "Please enter a question.", "", ""

    # Create query engine
    # NOTE: This is retrieval + synthesis. If you want strictly retrieval-only answers,
    # we can switch to returning top chunks only.
    query_engine = index.as_query_engine(similarity_top_k=int(top_k))

    # Run query
    resp = query_engine.query(question)
    answer = str(resp)

    # Pull retrieved nodes
    # LlamaIndex responses typically have source_nodes
    source_nodes = getattr(resp, "source_nodes", []) or []
    nodes = [sn.node for sn in source_nodes if getattr(sn, "node", None) is not None]

    contexts_md = format_contexts(nodes)

    metrics_md = ""
    if show_metrics:
        if not ground_truth or not ground_truth.strip():
            metrics_md = (
                "Add a **Ground Truth** (expected answer) to compute retrieval-only metrics.\n\n"
                "Example: `State Treasurer Colleen C. Davis`"
            )
        else:
            m = retrieval_only_metrics(question, ground_truth, nodes)
            metrics_md = (
                f"**Retrieval-only metrics (k={len(nodes)})**\n\n"
                f"- hit@k: `{m['hit@k']:.3f}`\n"
                f"- exact_gt_hit@k: `{m['exact_gt_hit@k']:.3f}`\n"
                f"- precision@k: `{m['precision@k']:.3f}`\n"
                f"- best_keyword_coverage: `{m['best_keyword_coverage']:.3f}`\n\n"
                f"✅ These metrics do **not** call an LLM."
            )

    return answer, contexts_md, metrics_md


# -----------------------------
# Gradio UI
# -----------------------------
TITLE = "Delaware ACFR RAG Explorer"
DESC = """
This app lets you ask questions over **Delaware Annual Comprehensive Financial Reports (ACFR/CAFR PDFs)** that you indexed locally.
It retrieves the most relevant chunks from the PDF corpus and shows:
- **Answer**
- **Retrieved Contexts** (which PDF + the exact chunk)
- Optional **Retrieval-only metrics** (no LLM calls)

Tip: Increase **Top-K** if the answer is buried deeper in the documents.
"""

with gr.Blocks() as demo:
    gr.Markdown(f"# {TITLE}\n{DESC}")

    with gr.Row():
        question = gr.Textbox(
            label="Ask a question",
            placeholder="e.g., What was the total revenue for Governmental Activities in FY2024?",
            lines=2,
        )

    with gr.Row():
        top_k = gr.Slider(1, 20, value=5, step=1, label="Top-K contexts to retrieve")
        show_metrics = gr.Checkbox(value=False, label="Show metrics")
        ground_truth = gr.Textbox(
            label="Ground Truth (optional, for metrics)",
            placeholder="Paste the expected answer here (optional)",
            lines=2,
        )

    run_btn = gr.Button("Run Query")

    gr.Markdown("## Answer")
    answer_out = gr.Textbox(lines=6, interactive=False)

    gr.Markdown("## Retrieved Contexts")
    contexts_out = gr.Markdown()

    with gr.Accordion("Metrics (optional)", open=False):
        metrics_out = gr.Markdown()

    run_btn.click(
        fn=rag_answer,
        inputs=[question, top_k, show_metrics, ground_truth],
        outputs=[answer_out, contexts_out, metrics_out],
    )

if __name__ == "__main__":
    demo.launch()
