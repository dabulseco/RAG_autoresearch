"""
run_experiment.py  —  EXPERIMENT RUNNER
=========================================
This script runs a single RAG experiment using the current CONFIG in rag_pipeline.py.
The AI agent calls this script after each modification to rag_pipeline.py.

Workflow (same pattern as Karpathy's autoresearch):
  1. Agent reads program.md for research direction
  2. Agent modifies CONFIG block in rag_pipeline.py
  3. Agent runs:  python run_experiment.py --id "exp_042" --notes "testing IVF index"
  4. Script evaluates, logs result to results.tsv, prints summary
  5. Agent reads results, decides to keep or revert, then repeats

Usage:
    python run_experiment.py --id "exp_001" --notes "baseline hybrid"
    python run_experiment.py --id "dense-bge-large" --notes "dense only, large model"

Author: Dylan / KapCC AI Lab
"""

import argparse
import sys
import traceback
from prepare import init_results_file, log_result
from rag_pipeline import run_evaluation, CONFIG


def main():
    # ── Parse command-line arguments ──────────────────────────────────
    parser = argparse.ArgumentParser(description="Run one RAG autoresearch experiment")
    parser.add_argument("--id",    type=str, required=True,  help="Short experiment identifier")
    parser.add_argument("--notes", type=str, default="",     help="Description of what was changed")
    args = parser.parse_args()

    # ── Initialize results log if this is the first run ───────────────
    init_results_file()

    # ── Print experiment header ────────────────────────────────────────
    print("\n" + "═"*60)
    print(f"  RAG AutoResearch — Experiment: {args.id}")
    print("═"*60)
    print(f"  Notes:            {args.notes or '(none)'}")
    print(f"  Retrieval mode:   {CONFIG['retrieval_mode']}")
    print(f"  Embedding model:  {CONFIG['embedding_model']}")
    print(f"  Chunk size:       {CONFIG['chunk_size']}  overlap: {CONFIG['chunk_overlap']}")
    print(f"  Top-k:            {CONFIG['top_k']}")
    print(f"  Hybrid alpha:     {CONFIG['hybrid_alpha']}")
    print(f"  Reranker:         {CONFIG['use_reranker']}")
    print(f"  FAISS index:      {CONFIG['faiss_index_type']}")
    print("═"*60)

    # ── Run evaluation ─────────────────────────────────────────────────
    try:
        result = run_evaluation(CONFIG)
    except Exception:
        print("\n[ERROR] Experiment crashed. Stack trace:")
        traceback.print_exc()
        print("\nCheck the error above. Fix rag_pipeline.py and re-run.")
        sys.exit(1)

    # ── Log result ─────────────────────────────────────────────────────
    log_result(result, experiment_id=args.id, notes=args.notes)

    # ── Print summary ──────────────────────────────────────────────────
    print("\n" + "─"*60)
    print("  RESULTS SUMMARY")
    print("─"*60)
    print(f"  Overall RAS:  {result['overall_ras']:.4f}   (higher is better)")
    print()
    for disc, metrics in result["per_discipline"].items():
        bar = "█" * int(metrics["ras"] * 20)
        print(f"  {disc:25s}  RAS={metrics['ras']:.4f}  {bar}")
    print()
    print(f"  Total elapsed: {result['elapsed_seconds']}s")
    print("─"*60)

    # Print the key lines the agent should grep for (mirrors Karpathy's design)
    print(f"\noverall_ras: {result['overall_ras']}")
    for disc, metrics in result["per_discipline"].items():
        print(f"{disc}_ras: {metrics['ras']}")


if __name__ == "__main__":
    main()
