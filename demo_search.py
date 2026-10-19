"""
Live retrieval demo: ask a question, see the top 5 passages from each
configuration, with each passage's edition year, section and page.

  A  dense only
  B  dense + BM25 (RRF)
  C  B + cross-encoder rerank
  D  C + recency-aware ranking

Retrieval logic and settings follow 4_evaluate.py.

  python demo_search.py "What margin is required on guarantees issued by banks?"
  python demo_search.py --q 2          # run benchmark question 2 and mark its gold passage
  python demo_search.py --list         # list the 16 benchmark questions
  python demo_search.py                # interactive: type questions, blank line to quit

Reads   : chunks.json, embeddings.npy (run 2_build_index.py first), eval_set.json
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
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

K = 5                # passages shown per configuration
CANDIDATES = 25      # how many go into the reranker
RRF_K = 60           # reciprocal rank fusion constant
RECENCY_WEIGHT = 0.15
CURRENT_YEAR = 2025


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class Retriever:
    def __init__(self):
        if not EMB_FILE.exists():
            raise SystemExit("embeddings.npy not found - run 2_build_index.py first")
        self.chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
        self.emb = np.load(EMB_FILE)
        print(f"loading {EMBED_MODEL} and {RERANK_MODEL} ...")
        self.model = SentenceTransformer(EMBED_MODEL)
        self.cross_encoder = CrossEncoder(RERANK_MODEL)
        self.bm25 = BM25Okapi([tokenize(c["embed_text"]) for c in self.chunks])
        print(f"ready: {len(self.chunks)} chunks indexed\n")

    def search(self, query):
        qvec = self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        dense = np.argsort(-(self.emb @ qvec))
        sparse = np.argsort(-self.bm25.get_scores(tokenize(query)))

        fused = np.zeros(len(self.chunks))
        for ranking in (dense[:CANDIDATES], sparse[:CANDIDATES]):
            for rank, idx in enumerate(ranking):
                fused[idx] += 1.0 / (RRF_K + rank + 1)
        cand = list(np.argsort(-fused)[:CANDIDATES])

        pairs = [(query, self.chunks[i]["embed_text"]) for i in cand]
        scores = np.asarray(self.cross_encoder.predict(pairs), dtype="float64")
        order = np.argsort(-scores)
        reranked, scores = [cand[i] for i in order], scores[order]

        lo, hi = scores.min(), scores.max()
        norm = (scores - lo) / (hi - lo) if hi > lo else np.zeros_like(scores)
        years = np.array([self.chunks[i]["year"] for i in reranked], dtype="float64")
        y_lo, y_hi = years.min(), years.max()
        recency = (years - y_lo) / (y_hi - y_lo) if y_hi > y_lo else np.zeros_like(years)
        recent = [reranked[i] for i in np.argsort(-(norm + RECENCY_WEIGHT * recency))]

        return {"A  dense only": list(dense[:K]),
                "B  dense + BM25 (RRF)": cand[:K],
                "C  + cross-encoder rerank": reranked[:K],
                "D  + recency-aware ranking": recent[:K]}


def show(retriever, query, gold_id=None):
    print("=" * 92)
    print(f"Q: {query}")
    for name, idxs in retriever.search(query).items():
        print("-" * 92)
        print(f"Config {name}")
        found = False
        for rank, i in enumerate(idxs, start=1):
            c = retriever.chunks[i]
            mark = ""
            if c["chunk_id"] == gold_id:
                mark, found = "  <== GOLD", True
            elif c["year"] != CURRENT_YEAR:
                mark = "  (older edition)"
            print(f"  {rank}. [{c['year']}] {c['doc_title']:<19} | {c['section'][:42]:<42} | p.{c['page']:<3}{mark}")
        if gold_id:
            print(f"  strict@5: {'HIT - current 2025 passage retrieved' if found else 'MISS'}")
    print("=" * 92 + "\n")


def main():
    args = sys.argv[1:]
    evalset = json.loads(EVAL_FILE.read_text(encoding="utf-8"))

    if args[:1] == ["--list"]:
        for n, item in enumerate(evalset, start=1):
            print(f"{n:>2}. [{item['gold_doc']}] {item['question']}")
        return

    retriever = Retriever()

    if args[:1] == ["--q"] and len(args) > 1:
        item = evalset[int(args[1]) - 1]
        show(retriever, item["question"], item["gold_chunk_id"])
        return

    if args:
        show(retriever, " ".join(args))
        return

    print("Type a question (blank line to quit).")
    while True:
        try:
            query = input("question > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query:
            break
        show(retriever, query)


if __name__ == "__main__":
    main()
