"""
prepare.py  —  FIXED UTILITIES (DO NOT MODIFY)
================================================
Equivalent to Karpathy's prepare.py.
Contains:
  - Benchmark data loader
  - RAS scoring function
  - Discipline definitions
  - Results file management

This file is NOT edited by the agent.
Author: Dylan / KapCC AI Lab
"""

import os
import json
import csv
from pathlib import Path
from typing import Dict, List
from datetime import datetime

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────

# All STEM disciplines included in the benchmark
DISCIPLINES = [
    "biology",
    "chemistry",
    "physics",
    "environmental_science",
    "computer_science",
]

# Where benchmark data lives
BENCHMARK_DIR = Path("./benchmark_data")

# Where results are saved (TSV log of all experiments)
RESULTS_PATH = Path("./results.tsv")

# Weights for computing the combined RAS score
RAS_WEIGHTS = {
    "hit_at_1": 0.50,
    "hit_at_3": 0.30,
    "mrr":      0.20,
}


# ─────────────────────────────────────────────
# BENCHMARK LOADER
# ─────────────────────────────────────────────

def load_benchmark(discipline: str) -> Dict:
    """
    Load the corpus documents and benchmark questions for a discipline.

    Expected directory structure:
        benchmark_data/
            biology/
                corpus.json       ← list of {text, source, discipline}
                questions.json    ← list of {query, relevant_source}
            chemistry/
                corpus.json
                questions.json
            ...

    Returns:
        {
            "documents": list of document dicts,
            "questions": list of question dicts,
        }

    Raises FileNotFoundError if benchmark data is missing.
    Run `python create_benchmark.py` to generate synthetic benchmark data.
    """
    corpus_path    = BENCHMARK_DIR / discipline / "corpus.json"
    questions_path = BENCHMARK_DIR / discipline / "questions.json"

    if not corpus_path.exists():
        raise FileNotFoundError(
            f"Corpus not found: {corpus_path}\n"
            f"Run: python create_benchmark.py"
        )

    with open(corpus_path)    as f: documents = json.load(f)
    with open(questions_path) as f: questions = json.load(f)

    return {"documents": documents, "questions": questions}


# ─────────────────────────────────────────────
# SCORING FUNCTION
# ─────────────────────────────────────────────

def compute_ras(hit_at_1: float, hit_at_3: float, mrr: float) -> float:
    """
    Compute the Retrieval Accuracy Score (RAS).
    This is the single optimization target — higher is better.

    RAS = 0.50 * Hit@1 + 0.30 * Hit@3 + 0.20 * MRR

    Args:
        hit_at_1: fraction of queries where correct doc was rank #1
        hit_at_3: fraction of queries where correct doc was in top 3
        mrr:      Mean Reciprocal Rank across all queries

    Returns:
        RAS score between 0.0 and 1.0
    """
    return (
        RAS_WEIGHTS["hit_at_1"] * hit_at_1 +
        RAS_WEIGHTS["hit_at_3"] * hit_at_3 +
        RAS_WEIGHTS["mrr"]      * mrr
    )


# ─────────────────────────────────────────────
# RESULTS LOGGING
# ─────────────────────────────────────────────

def init_results_file():
    """
    Create results.tsv with a header row if it doesn't exist.
    Called once at the start of a new experiment session.
    """
    if not RESULTS_PATH.exists():
        with open(RESULTS_PATH, "w", newline="") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow([
                "timestamp", "experiment_id",
                "overall_ras",
                "biology_ras", "chemistry_ras", "physics_ras",
                "environmental_science_ras", "computer_science_ras",
                "chunk_size", "chunk_overlap", "embedding_model",
                "retrieval_mode", "top_k", "hybrid_alpha",
                "use_reranker", "faiss_index_type",
                "elapsed_seconds", "notes",
            ])
        print(f"[Results] Initialized {RESULTS_PATH}")


def log_result(result: Dict, experiment_id: str, notes: str = ""):
    """
    Append one experiment result to results.tsv.

    Args:
        result:        output dict from rag_pipeline.run_evaluation()
        experiment_id: short label like "exp_001" or "hybrid-bge-512"
        notes:         optional free-text description of what was tried
    """
    cfg = result["config"]
    pd  = result["per_discipline"]

    row = [
        datetime.now().isoformat(timespec="seconds"),
        experiment_id,
        result["overall_ras"],
        pd.get("biology",              {}).get("ras", ""),
        pd.get("chemistry",            {}).get("ras", ""),
        pd.get("physics",              {}).get("ras", ""),
        pd.get("environmental_science",{}).get("ras", ""),
        pd.get("computer_science",     {}).get("ras", ""),
        cfg["chunk_size"],
        cfg["chunk_overlap"],
        cfg["embedding_model"],
        cfg["retrieval_mode"],
        cfg["top_k"],
        cfg["hybrid_alpha"],
        cfg["use_reranker"],
        cfg["faiss_index_type"],
        result["elapsed_seconds"],
        notes,
    ]

    with open(RESULTS_PATH, "a", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(row)

    print(f"[Results] Logged experiment '{experiment_id}' → RAS={result['overall_ras']:.4f}")
