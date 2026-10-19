"""
Step 4: Evaluate retrieval across four configurations.

  A  dense only                      (baseline)
  B  dense + BM25 hybrid (RRF)
  C  hybrid + cross-encoder rerank
  D  hybrid + rerank + recency-aware ranking

Reads   : chunks.json, embeddings.npy, eval_set.json
Writes  : results.json, failures.json
"""

import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

CHUNKS_FILE = Path("chunks.json")
EMB_FILE = Path("embeddings.npy")
EVAL_FILE = Path("eval_set.json")
RESULTS_FILE = Path("results.json")
FAILURES_FILE = Path("failures.json")

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

K = 5                # we report Recall@5
CANDIDATES = 25      # how many go into the reranker
RRF_K = 60           # reciprocal rank fusion constant
RECENCY_WEIGHT = 0.15


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


# ----------------------------------------------------------------------
# retrieval configurations
# ----------------------------------------------------------------------

def dense_ranking(qvec, emb):
    scores = emb @ qvec
    return np.argsort(-scores)


def rrf_fuse(rank_lists, n_docs):
    """Reciprocal rank fusion over several ranked index lists."""
    score = np.zeros(n_docs)
    for ranking in rank_lists:
        for rank, idx in enumerate(ranking):
            score[idx] += 1.0 / (RRF_K + rank + 1)
    return np.argsort(-score)


def rerank(query, cand_idx, chunks, cross_encoder):
    pairs = [(query, chunks[i]["embed_text"]) for i in cand_idx]
    scores = np.asarray(cross_encoder.predict(pairs), dtype="float64")
    order = np.argsort(-scores)
    return [cand_idx[i] for i in order], scores[order]


def apply_recency(cand_idx, scores, chunks):
    """Break near-ties in favour of the most recent version."""
    lo, hi = scores.min(), scores.max()
    norm = (scores - lo) / (hi - lo) if hi > lo else np.zeros_like(scores)

    years = np.array([chunks[i]["year"] for i in cand_idx], dtype="float64")
    y_lo, y_hi = years.min(), years.max()
    recency = (years - y_lo) / (y_hi - y_lo) if y_hi > y_lo else np.zeros_like(years)

    final = norm + RECENCY_WEIGHT * recency
    order = np.argsort(-final)
    return [cand_idx[i] for i in order]


# ----------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------

def score_run(retrieved_ids, retrieved_keys, gold_id, gold_key):
    strict_hit = gold_id in retrieved_ids[:K]
    lenient_hit = gold_key in retrieved_keys[:K]
    rr = 0.0
    for rank, cid in enumerate(retrieved_ids[:K], start=1):
        if cid == gold_id:
            rr = 1.0 / rank
            break
    return strict_hit, lenient_hit, rr


def main():
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    emb = np.load(EMB_FILE)
    evalset = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    print(f"{len(chunks)} chunks | {len(evalset)} eval questions\n")

    section_keys = [f"{c['doc_slug']}||{c['section']}" for c in chunks]
    chunk_ids = [c["chunk_id"] for c in chunks]

    print("building BM25 index ...")
    bm25 = BM25Okapi([tokenize(c["embed_text"]) for c in chunks])

    print(f"loading {EMBED_MODEL} ...")
    embedder = SentenceTransformer(EMBED_MODEL)
    print(f"loading {RERANK_MODEL} ...")
    cross_encoder = CrossEncoder(RERANK_MODEL)

    configs = ["A dense only", "B + BM25 hybrid", "C + reranker", "D + recency"]
    agg = {c: {"strict": 0, "lenient": 0, "mrr": 0.0} for c in configs}
    failures = []

    print(f"\nevaluating {len(evalset)} questions ...")
    for n, item in enumerate(evalset, start=1):
        query = item["question"]
        gold_id = item["gold_chunk_id"]
        gold_key = item["gold_section_key"]

        qvec = embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        dense_rank = dense_ranking(qvec, emb)
        bm25_rank = np.argsort(-bm25.get_scores(tokenize(query)))

        runs = {}
        runs["A dense only"] = list(dense_rank[:K])

        fused = rrf_fuse([dense_rank[:CANDIDATES], bm25_rank[:CANDIDATES]], len(chunks))
        candidates = list(fused[:CANDIDATES])
        runs["B + BM25 hybrid"] = candidates[:K]

        reranked, rr_scores = rerank(query, candidates, chunks, cross_encoder)
        runs["C + reranker"] = reranked[:K]

        runs["D + recency"] = apply_recency(reranked, rr_scores, chunks)[:K]

        for name, idxs in runs.items():
            ids = [chunk_ids[i] for i in idxs]
            keys = [section_keys[i] for i in idxs]
            s, l, rr = score_run(ids, keys, gold_id, gold_key)
            agg[name]["strict"] += int(s)
            agg[name]["lenient"] += int(l)
            agg[name]["mrr"] += rr

            if name == "D + recency" and not l:
                failures.append({
                    "question": query,
                    "gold_doc": item["gold_doc"],
                    "gold_section": item["gold_section"],
                    "retrieved": [
                        {"chunk_id": chunk_ids[i],
                         "year": chunks[i]["year"],
                         "section": chunks[i]["section"][:50]}
                        for i in idxs
                    ],
                })

        if n % 5 == 0:
            print(f"  {n}/{len(evalset)}")

    # ---- report ----
    total = len(evalset)
    rows = []
    print("\n" + "=" * 66)
    print(f"RESULTS  (n={total} questions, k={K})")
    print("=" * 66)
    print(f"{'configuration':<20} {'Recall@5':>10} {'strict@5':>10} {'MRR':>8}")
    print("-" * 66)
    for name in configs:
        a = agg[name]
        row = {
            "config": name,
            "recall_at_5_lenient": round(a["lenient"] / total, 3),
            "recall_at_5_strict": round(a["strict"] / total, 3),
            "mrr": round(a["mrr"] / total, 3),
        }
        rows.append(row)
        print(f"{name:<20} {row['recall_at_5_lenient']:>10.3f} "
              f"{row['recall_at_5_strict']:>10.3f} {row['mrr']:>8.3f}")
    print("-" * 66)
    print("Recall@5 = right section, any year   (topical retrieval)")
    print("strict@5 = right section, 2025 copy  (recency handling)")
    print("=" * 66)

    RESULTS_FILE.write_text(json.dumps({"n": total, "k": K, "rows": rows}, indent=2), encoding="utf-8")
    FAILURES_FILE.write_text(json.dumps(failures, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nsaved {RESULTS_FILE} and {FAILURES_FILE} ({len(failures)} failures to inspect)")


if __name__ == "__main__":
    main()