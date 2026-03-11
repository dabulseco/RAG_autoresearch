"""
rag_pipeline.py  —  THE FILE THE AGENT MODIFIES
=================================================
This is the equivalent of Karpathy's train.py.
The AI agent edits this file to test different RAG configurations.
Everything here is "fair game": chunking, embeddings, retrieval strategy, reranking, etc.

Evaluation metric: Retrieval Accuracy Score (RAS)
  - Hit@1:  Was the correct document the #1 result?     (weight: 0.50)
  - Hit@3:  Was it in the top 3?                        (weight: 0.30)
  - MRR:    Mean Reciprocal Rank across all queries     (weight: 0.20)
  Combined into a single RAS score (0.0 – 1.0). Higher is better.

Author: Dylan / KapCC AI Lab
Inspired by: karpathy/autoresearch
"""

# ─────────────────────────────────────────────
# SECTION 1: IMPORTS
# ─────────────────────────────────────────────
import os
import json
import time
import torch
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple

# Chunking & text utilities
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Embeddings — CUDA-accelerated via sentence-transformers
from sentence_transformers import SentenceTransformer

# Vector store — FAISS with GPU support
import faiss

# Sparse retrieval (BM25) for hybrid search
from rank_bm25 import BM25Okapi

# Utilities from prepare.py (benchmark loader, scorer)
from prepare import load_benchmark, compute_ras, DISCIPLINES, RESULTS_PATH


# ─────────────────────────────────────────────
# SECTION 2: CONFIGURATION  ← AGENT EDITS HERE
# All tuneable parameters are in this one block.
# ─────────────────────────────────────────────

CONFIG = {

    # --- Chunking Strategy ---
    "chunk_size":        512,       # characters per chunk
    "chunk_overlap":     64,        # overlap between chunks
    "splitter_type":     "recursive",  # "recursive" | "sentence" | "fixed"

    # --- Embedding Model ---
    # Must be a sentence-transformers compatible model.
    # GPU will be used automatically if available.
    "embedding_model":   "BAAI/bge-base-en-v1.5",
    "embedding_batch":   64,        # batch size for GPU encoding

    # --- Retrieval Strategy ---
    "retrieval_mode":    "hybrid",  # "dense" | "sparse" | "hybrid"
    "top_k":             5,         # number of chunks to retrieve
    "hybrid_alpha":      0.6,       # weight for dense score in hybrid (0=sparse only, 1=dense only)

    # --- Reranking ---
    "use_reranker":      False,     # set True to enable cross-encoder reranking
    "reranker_model":    "cross-encoder/ms-marco-MiniLM-L-6-v2",

    # --- FAISS Index Type ---
    "faiss_index_type":  "flat",    # "flat" (exact) | "ivf" (approximate, faster for large corpora)
    "faiss_nlist":       100,       # only used when faiss_index_type = "ivf"

    # --- Discipline Filter ---
    # "all" runs evaluation on every STEM discipline in the benchmark.
    # Or specify a list, e.g. ["biology", "chemistry"]
    "disciplines":       "all",
}


# ─────────────────────────────────────────────
# SECTION 3: CHUNKER
# Splits raw discipline corpus into retrievable chunks.
# ─────────────────────────────────────────────

def build_chunks(documents: List[Dict], config: Dict) -> List[Dict]:
    """
    Split a list of documents into smaller chunks for indexing.

    Each document dict has:
        { "text": str, "source": str, "discipline": str }

    Returns a list of chunk dicts:
        { "text": str, "source": str, "discipline": str, "chunk_id": int }
    """
    if config["splitter_type"] == "recursive":
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=config["chunk_size"],
            chunk_overlap=config["chunk_overlap"],
        )
    else:
        # "fixed" — simple fixed-size windows
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=config["chunk_size"],
            chunk_overlap=0,
        )

    chunks = []
    for doc in documents:
        splits = splitter.split_text(doc["text"])
        for i, split in enumerate(splits):
            chunks.append({
                "text":       split,
                "source":     doc["source"],
                "discipline": doc["discipline"],
                "chunk_id":   len(chunks),
            })
    return chunks


# ─────────────────────────────────────────────
# SECTION 4: EMBEDDER (GPU-ACCELERATED)
# Encodes chunks into dense vectors using CUDA.
# ─────────────────────────────────────────────

def build_embeddings(chunks: List[Dict], config: Dict) -> Tuple[np.ndarray, SentenceTransformer]:
    """
    Encode all chunk texts into dense vectors using the configured model.
    Uses CUDA GPU automatically if available.

    Returns:
        embeddings: np.ndarray of shape (num_chunks, embedding_dim)
        model:      the loaded SentenceTransformer model (kept for query encoding)
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  [Embedder] Using device: {device}")
    print(f"  [Embedder] Model: {config['embedding_model']}")

    model = SentenceTransformer(config["embedding_model"], device=device)

    texts = [c["text"] for c in chunks]
    embeddings = model.encode(
        texts,
        batch_size=config["embedding_batch"],
        show_progress_bar=True,
        normalize_embeddings=True,   # L2 normalize for cosine similarity via dot product
        convert_to_numpy=True,
    )
    return embeddings.astype(np.float32), model


# ─────────────────────────────────────────────
# SECTION 5: FAISS INDEX (GPU-ACCELERATED)
# Builds a vector index for fast dense retrieval.
# ─────────────────────────────────────────────

def build_faiss_index(embeddings: np.ndarray, config: Dict) -> faiss.Index:
    """
    Build a FAISS index from the embedding matrix.
    Moves the index to GPU if CUDA is available.

    Args:
        embeddings: float32 array of shape (N, D)
        config: pipeline config dict

    Returns:
        A FAISS index (on GPU if available)
    """
    dim = embeddings.shape[1]

    if config["faiss_index_type"] == "ivf":
        # Approximate nearest neighbors — faster for large corpora
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, config["faiss_nlist"], faiss.METRIC_INNER_PRODUCT)
        index.train(embeddings)
    else:
        # Exact nearest neighbors — best for smaller corpora
        index = faiss.IndexFlatIP(dim)

    index.add(embeddings)

    # Move to GPU if FAISS GPU resources are available
    if torch.cuda.is_available():
        try:
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)
            print("  [FAISS] Index moved to GPU.")
        except Exception as e:
            print(f"  [FAISS] GPU transfer failed ({e}), using CPU index.")

    print(f"  [FAISS] Index built: {index.ntotal} vectors, dim={dim}")
    return index


# ─────────────────────────────────────────────
# SECTION 6: BM25 SPARSE INDEX
# Keyword-based retrieval for hybrid search.
# ─────────────────────────────────────────────

def build_bm25_index(chunks: List[Dict]) -> BM25Okapi:
    """
    Build a BM25 sparse retrieval index from chunk texts.
    Tokenized by simple whitespace split (fast, good enough for BM25).
    """
    tokenized = [c["text"].lower().split() for c in chunks]
    return BM25Okapi(tokenized)


# ─────────────────────────────────────────────
# SECTION 7: RETRIEVER
# Retrieves top-k chunks for a query.
# Supports dense, sparse, and hybrid modes.
# ─────────────────────────────────────────────

def retrieve(
    query: str,
    embed_model: SentenceTransformer,
    faiss_index: faiss.Index,
    bm25_index: BM25Okapi,
    chunks: List[Dict],
    config: Dict,
) -> List[Dict]:
    """
    Retrieve the top-k most relevant chunks for a query.

    Modes:
        "dense"  — FAISS cosine similarity only
        "sparse" — BM25 keyword match only
        "hybrid" — weighted combination of both scores

    Returns list of chunk dicts sorted by relevance (most relevant first).
    """
    k = config["top_k"]
    mode = config["retrieval_mode"]
    n = len(chunks)

    # --- Dense retrieval ---
    if mode in ("dense", "hybrid"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        q_emb = embed_model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        dense_scores_raw, dense_indices = faiss_index.search(q_emb, n)
        # Build score array indexed by chunk position
        dense_scores = np.zeros(n)
        for rank, idx in enumerate(dense_indices[0]):
            if idx >= 0:
                dense_scores[idx] = dense_scores_raw[0][rank]
        # Normalize to [0, 1]
        if dense_scores.max() > 0:
            dense_scores = (dense_scores - dense_scores.min()) / (dense_scores.max() - dense_scores.min() + 1e-9)

    # --- Sparse retrieval ---
    if mode in ("sparse", "hybrid"):
        tokenized_query = query.lower().split()
        bm25_raw = np.array(bm25_index.get_scores(tokenized_query))
        # Normalize to [0, 1]
        if bm25_raw.max() > 0:
            sparse_scores = (bm25_raw - bm25_raw.min()) / (bm25_raw.max() - bm25_raw.min() + 1e-9)
        else:
            sparse_scores = bm25_raw

    # --- Combine scores ---
    if mode == "dense":
        final_scores = dense_scores
    elif mode == "sparse":
        final_scores = sparse_scores
    else:  # hybrid
        alpha = config["hybrid_alpha"]
        final_scores = alpha * dense_scores + (1 - alpha) * sparse_scores

    # Get top-k indices
    top_indices = np.argsort(final_scores)[::-1][:k]
    results = [chunks[i] for i in top_indices]
    return results


# ─────────────────────────────────────────────
# SECTION 8: OPTIONAL RERANKER
# Cross-encoder reranking for higher precision.
# ─────────────────────────────────────────────

def rerank(query: str, candidates: List[Dict], config: Dict) -> List[Dict]:
    """
    Rerank retrieved candidates using a cross-encoder model.
    Much more accurate than bi-encoder similarity, but slower.
    Only runs if config["use_reranker"] is True.
    """
    if not config["use_reranker"]:
        return candidates  # pass-through

    from sentence_transformers import CrossEncoder
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cross_encoder = CrossEncoder(config["reranker_model"], device=device)

    pairs = [(query, c["text"]) for c in candidates]
    scores = cross_encoder.predict(pairs)

    ranked = sorted(zip(scores, candidates), reverse=True, key=lambda x: x[0])
    return [c for _, c in ranked]


# ─────────────────────────────────────────────
# SECTION 9: MAIN EVALUATION LOOP
# Runs the full benchmark for all disciplines.
# This is called by run_experiment.py.
# ─────────────────────────────────────────────

def run_evaluation(config: Dict) -> Dict:
    """
    Full end-to-end evaluation of the RAG pipeline.

    1. Load benchmark corpus + questions for each discipline
    2. Build chunks, embeddings, and indices
    3. Run every benchmark question through retrieval
    4. Compute RAS (Retrieval Accuracy Score) per discipline and overall
    5. Return results dict

    Returns:
        {
          "overall_ras": float,
          "per_discipline": { "biology": float, "chemistry": float, ... },
          "config": dict,
          "elapsed_seconds": float,
        }
    """
    start_time = time.time()
    disciplines = DISCIPLINES if config["disciplines"] == "all" else config["disciplines"]

    all_results = {}

    for discipline in disciplines:
        print(f"\n{'='*50}")
        print(f"  Discipline: {discipline.upper()}")
        print(f"{'='*50}")

        # 1. Load corpus documents and benchmark questions
        data = load_benchmark(discipline)
        documents = data["documents"]   # list of {text, source, discipline}
        questions = data["questions"]   # list of {query, relevant_source}

        # 2. Build chunks
        print(f"  Building chunks (size={config['chunk_size']}, overlap={config['chunk_overlap']})...")
        chunks = build_chunks(documents, config)
        print(f"  Total chunks: {len(chunks)}")

        # 3. Build embeddings (GPU)
        print("  Encoding embeddings...")
        embeddings, embed_model = build_embeddings(chunks, config)

        # 4. Build indices
        print("  Building FAISS index...")
        faiss_index = build_faiss_index(embeddings, config)
        print("  Building BM25 index...")
        bm25_index = build_bm25_index(chunks)

        # 5. Evaluate all questions
        hits_at_1, hits_at_3, rr_scores = [], [], []

        for q in questions:
            query          = q["query"]
            relevant_src   = q["relevant_source"]

            candidates = retrieve(query, embed_model, faiss_index, bm25_index, chunks, config)
            candidates = rerank(query, candidates, config)

            retrieved_sources = [c["source"] for c in candidates]

            # Hit@1
            hits_at_1.append(1.0 if retrieved_sources[0] == relevant_src else 0.0)

            # Hit@3
            hits_at_3.append(1.0 if relevant_src in retrieved_sources[:3] else 0.0)

            # Reciprocal Rank
            try:
                rank = retrieved_sources.index(relevant_src) + 1
                rr_scores.append(1.0 / rank)
            except ValueError:
                rr_scores.append(0.0)

        # 6. Compute RAS
        ras = compute_ras(
            hit_at_1=np.mean(hits_at_1),
            hit_at_3=np.mean(hits_at_3),
            mrr=np.mean(rr_scores),
        )
        all_results[discipline] = {
            "ras":      round(ras, 6),
            "hit@1":    round(np.mean(hits_at_1), 4),
            "hit@3":    round(np.mean(hits_at_3), 4),
            "mrr":      round(np.mean(rr_scores), 4),
            "n_chunks": len(chunks),
            "n_questions": len(questions),
        }
        print(f"  RAS={ras:.4f}  Hit@1={np.mean(hits_at_1):.3f}  Hit@3={np.mean(hits_at_3):.3f}  MRR={np.mean(rr_scores):.3f}")

    # Overall RAS = mean across disciplines
    overall_ras = np.mean([v["ras"] for v in all_results.values()])
    elapsed = time.time() - start_time

    return {
        "overall_ras":    round(overall_ras, 6),
        "per_discipline": all_results,
        "config":         config,
        "elapsed_seconds": round(elapsed, 1),
    }
