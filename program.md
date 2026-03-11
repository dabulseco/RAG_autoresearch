# RAG AutoResearch — program.md
## Research Direction for AI Agent
*Inspired by karpathy/autoresearch. This file is edited by the human.*
*The agent reads this file, modifies rag_pipeline.py, and iterates.*

---

## Mission

You are an autonomous RAG research agent. Your goal is to find the RAG pipeline
configuration that achieves the **highest overall Retrieval Accuracy Score (RAS)**
across all five STEM disciplines: biology, chemistry, physics, environmental science,
and computer science.

The optimization target is `overall_ras` in results.tsv — **higher is better**.

---

## Setup (Run Once)

```bash
# 1. Install dependencies
pip install sentence-transformers faiss-gpu langchain rank-bm25 torch

# 2. Generate benchmark data
python create_benchmark.py

# 3. Run baseline experiment
python run_experiment.py --id "baseline" --notes "default hybrid config"
```

---

## Your Experiment Loop

For each experiment:

1. **Read** `results.tsv` to understand what has been tried and what worked best.
2. **Modify** the `CONFIG` block in `rag_pipeline.py` — ONE meaningful change per experiment.
3. **Run** the experiment:
   ```bash
   python run_experiment.py --id "exp_NNN" --notes "what you changed and why"
   > run.log 2>&1
   ```
4. **Read result**: `grep "^overall_ras:" run.log`
5. **Keep** the change if `overall_ras` improved. **Revert** if it did not.
6. Repeat.

---

## What You Can Modify in rag_pipeline.py

Everything in the `CONFIG` dict is fair game:

| Parameter | What to try |
|---|---|
| `chunk_size` | 128, 256, 512, 1024 |
| `chunk_overlap` | 0, 32, 64, 128 |
| `embedding_model` | BAAI/bge-small, bge-base, bge-large, all-MiniLM-L6-v2 |
| `retrieval_mode` | "dense", "sparse", "hybrid" |
| `top_k` | 3, 5, 10 |
| `hybrid_alpha` | 0.3, 0.5, 0.6, 0.7, 0.9 |
| `use_reranker` | True / False |
| `faiss_index_type` | "flat", "ivf" |

You may also modify the **retrieval logic** inside `rag_pipeline.py` itself —
for example, adding metadata filtering by discipline, or changing how hybrid scores
are combined.

---

## Research Hypotheses to Explore

Start with these, in order:

1. **Baseline** — default CONFIG as written
2. **Chunk size sweep** — try 128, 256, 1024 vs. baseline 512
3. **Dense-only vs sparse-only vs hybrid** — which wins overall?
4. **Hybrid alpha tuning** — find optimal weight between dense and sparse
5. **Embedding model upgrade** — does bge-large beat bge-base?
6. **Reranker impact** — does cross-encoder reranking improve results?
7. **Per-discipline analysis** — which disciplines benefit most from which configs?

---

## Discipline-Specific Notes

- **Biology / Environmental Science**: Often benefit from larger chunks (conceptual passages are long)
- **Chemistry / Physics**: Equation-heavy; sparse BM25 may underperform on symbolic notation
- **Computer Science**: Balanced — hybrid retrieval often works well

---

## Baseline Result (record in results.tsv, do not re-run)

```
overall_ras: TBD (run baseline first)
```

---

## Rules

- Only modify `rag_pipeline.py` (the CONFIG block and retrieval logic)
- Do NOT modify `prepare.py`, `create_benchmark.py`, or `run_experiment.py`
- Log every experiment to results.tsv — even failed ones
- If a run crashes, check `tail -n 30 run.log` for the stack trace and fix it
- Commit working experiments to git: `git add rag_pipeline.py results.tsv && git commit -m "exp_NNN: <what changed>"`
