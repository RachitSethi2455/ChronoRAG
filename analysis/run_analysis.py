"""
End-term analysis (does not modify the pipeline; reuses 4_evaluate.py's settings).

  1. Tie robustness  - every configuration under many random orders of exactly tied scores
  2. Recency sweep   - Config D with recency weights 0 ... 1.0
  3. Baselines       - recency as a tie-breaker only; "latest edition only" index
  4. Staleness       - how many older-edition passages each configuration puts in the top 5
  5. Error analysis  - per-question outcome of every configuration

  python analysis/run_analysis.py [tie_orders]      (run from the repo root; default 30)

Reads   : chunks.json, embeddings.npy, eval_set.json
Writes  : analysis/analysis_results.json
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

CHUNKS_FILE = Path("chunks.json")
EMB_FILE = Path("embeddings.npy")
EVAL_FILE = Path("eval_set.json")
OUT_FILE = Path("analysis/analysis_results.json")

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
K, CANDIDATES, RRF_K, RECENCY_WEIGHT = 5, 25, 60, 0.15      # as in 4_evaluate.py
SWEEP = [0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0]
CURRENT_YEAR = 2025
TIE_ORDERS = int(sys.argv[1]) if len(sys.argv) > 1 else 30


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
evalset = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
emb = np.load(EMB_FILE)
ids = [c["chunk_id"] for c in chunks]
keys = [f"{c['doc_slug']}||{c['section']}" for c in chunks]
years = np.array([c["year"] for c in chunks], dtype="float64")
latest_mask = years == CURRENT_YEAR

print("loading models ...", flush=True)
embedder = SentenceTransformer(EMBED_MODEL)
cross_encoder = CrossEncoder(RERANK_MODEL)
bm25 = BM25Okapi([tokenize(c["embed_text"]) for c in chunks])

PRE = []
for item in evalset:
    qv = embedder.encode([item["question"]], normalize_embeddings=True, convert_to_numpy=True)[0]
    PRE.append((item, emb @ qv, bm25.get_scores(tokenize(item["question"]))))

_ce = {}


def ce_scores(question, cand):
    need = [i for i in cand if (question, i) not in _ce]
    if need:
        for i, s in zip(need, cross_encoder.predict([(question, chunks[i]["embed_text"]) for i in need])):
            _ce[(question, i)] = float(s)
    return np.array([_ce[(question, i)] for i in cand])


def rank(scores, rng, secondary=None):
    """Indices by descending score. Exact ties: by `secondary` (descending) if given, then random
    (rng) or numpy's default order (rng=None, which reproduces 4_evaluate.py)."""
    if rng is None and secondary is None:
        return np.argsort(-scores)
    tb = rng.random(len(scores)) if rng is not None else np.zeros(len(scores))
    if secondary is None:
        return np.lexsort((tb, -scores))
    return np.lexsort((tb, -secondary, -scores))


def minmax(x):
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def retrieve(dense_s, bm25_s, question, rng, mask=None):
    """Return {config: top-K indices} for one question."""
    if mask is not None:                       # restrict the index (latest-edition baseline)
        dense_s = np.where(mask, dense_s, -np.inf)
        bm25_s = np.where(mask, bm25_s, -np.inf)
    dense = rank(dense_s, rng)
    sparse = rank(bm25_s, rng)
    fused = np.zeros(len(chunks))
    for ranking in (dense[:CANDIDATES], sparse[:CANDIDATES]):
        for r, idx in enumerate(ranking):
            fused[idx] += 1.0 / (RRF_K + r + 1)
    cand = list(rank(fused, rng)[:CANDIDATES])
    s = ce_scores(question, cand)
    o = rank(s, rng)
    rr, s = [cand[i] for i in o], s[o]
    out = {"A": list(dense[:K]), "B": cand[:K], "C": rr[:K]}
    if mask is not None:
        return out
    yr = years[rr]
    norm, rec = minmax(s), minmax(yr)
    for w in SWEEP:
        out[f"D@{w}"] = [rr[i] for i in rank(norm + w * rec, rng)][:K]
    out["T"] = [rr[i] for i in rank(s, rng, secondary=yr)][:K]       # year only breaks exact ties
    return out


def score(top, item):
    tid = [ids[i] for i in top]
    strict = item["gold_chunk_id"] in tid
    lenient = item["gold_section_key"] in [keys[i] for i in top]
    rr = next((1.0 / (r + 1) for r, c in enumerate(tid) if c == item["gold_chunk_id"]), 0.0)
    stale = sum(years[i] != CURRENT_YEAR for i in top)
    return lenient, strict, rr, stale


def run_once(rng):
    agg, perq = {}, {}
    for qn, (item, d, b) in enumerate(PRE):
        tops = retrieve(d, b, item["question"], rng)
        tops.update({f"L-{k}": v for k, v in retrieve(d, b, item["question"], rng, mask=latest_mask).items()})
        for cfg, top in tops.items():
            l, s, rr, st = score(top, item)
            a = agg.setdefault(cfg, [0, 0, 0.0, 0])
            a[0] += l; a[1] += s; a[2] += rr; a[3] += st
            perq.setdefault(cfg, []).append((bool(l), bool(s), rr))
    n = len(PRE)
    return {c: {"recall": v[0] / n, "strict": v[1] / n, "mrr": v[2] / n, "stale_per_q": v[3] / n} for c, v in agg.items()}, perq


# published order (numpy default tie handling) - reproduces results.json for A-D
published, published_perq = run_once(None)

runs, perq_runs = [], []
rng = np.random.default_rng(0)
for t in range(TIE_ORDERS):
    r, p = run_once(rng)
    runs.append(r); perq_runs.append(p)
    pct = (t + 1) * 100 // TIE_ORDERS
    print(f"\r[{'#' * (pct // 4):<25}] {pct:3d}%  tie order {t + 1}/{TIE_ORDERS}", end="", flush=True)
print("\n")

summary = {}
for cfg in published:
    vals = {m: [r[cfg][m] for r in runs] for m in ("recall", "strict", "mrr", "stale_per_q")}
    summary[cfg] = {"published": published[cfg],
                    **{m: {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))} for m, v in vals.items()}}

per_question = []
for qn, (item, _, _) in enumerate(PRE):
    row = {"n": qn + 1, "question": item["question"], "doc": item["gold_doc"], "gold": item["gold_chunk_id"]}
    for cfg in ("A", "B", "C", "D@0.15", "T", "L-C"):
        row[cfg] = {"section_hit_rate": float(np.mean([p[cfg][qn][0] for p in perq_runs])),
                    "strict_hit_rate": float(np.mean([p[cfg][qn][1] for p in perq_runs])),
                    "published_strict": published_perq[cfg][qn][1]}
    per_question.append(row)

OUT_FILE.parent.mkdir(exist_ok=True)
OUT_FILE.write_text(json.dumps({"tie_orders": TIE_ORDERS, "n_questions": len(PRE), "sweep": SWEEP,
                                "configs": summary, "per_question": per_question}, indent=1), encoding="utf-8")

print(f"{'config':<9}{'Recall@5':>10}{'strict@5 mean [min-max]':>27}{'MRR mean [min-max]':>24}{'old/top5':>10}")
for cfg in ["A", "B", "C"] + [f"D@{w}" for w in SWEEP] + ["T", "L-A", "L-B", "L-C"]:
    s = summary[cfg]
    print(f"{cfg:<9}{s['recall']['mean']:>10.3f}"
          f"{s['strict']['mean']:>10.3f} [{s['strict']['min']:.3f}-{s['strict']['max']:.3f}]"
          f"{s['mrr']['mean']:>10.3f} [{s['mrr']['min']:.3f}-{s['mrr']['max']:.3f}]{s['stale_per_q']['mean']:>8.2f}")
print(f"\nsaved {OUT_FILE}")
