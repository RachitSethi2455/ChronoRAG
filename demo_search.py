"""
Live retrieval demo: ask a question, see the top 5 passages from
Config A (dense) and Config B (dense + BM25 via RRF), with each
passage's edition year, section and page.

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
from sentence_transformers import SentenceTransformer

CHUNKS_FILE = Path("chunks.json")
EMB_FILE = Path("embeddings.npy")
EVAL_FILE = Path("eval_set.json")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

K = 5                # passages shown per configuration
CANDIDATES = 25      # how many each retriever contributes to fusion
RRF_K = 60           # reciprocal rank fusion constant
CURRENT_YEAR = 2025


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class Retriever:
    def __init__(self):
        if not EMB_FILE.exists():
            raise SystemExit("embeddings.npy not found - run 2_build_index.py first")
        self.chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
        self.emb = np.load(EMB_FILE)
        print(f"loading {MODEL_NAME} ...")
        self.model = SentenceTransformer(MODEL_NAME)
        self.bm25 = BM25Okapi([tokenize(c["embed_text"]) for c in self.chunks])
        print(f"ready: {len(self.chunks)} chunks indexed\n")

    def search(self, query):
        qvec = self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        cos = self.emb @ qvec
        dense = np.argsort(-cos)
        sparse = np.argsort(-self.bm25.get_scores(tokenize(query)))

        fused = np.zeros(len(self.chunks))
        for ranking in (dense[:CANDIDATES], sparse[:CANDIDATES]):
            for rank, idx in enumerate(ranking):
                fused[idx] += 1.0 / (RRF_K + rank + 1)
        hybrid = np.argsort(-fused)
        return {"A  dense only": (list(dense[:K]), cos),
                "B  dense + BM25 (RRF)": (list(hybrid[:K]), cos)}


def show(retriever, query, gold_id=None):
    print("=" * 96)
    print(f"Q: {query}")
    for name, (idxs, cos) in retriever.search(query).items():
        print("-" * 96)
        print(f"Config {name}")
        found = False
        for rank, i in enumerate(idxs, start=1):
            c = retriever.chunks[i]
            mark = ""
            if c["chunk_id"] == gold_id:
                mark, found = "  <== GOLD", True
            elif c["year"] != CURRENT_YEAR:
                mark = "  (older edition)"
            print(f"  {rank}. cos {cos[i]:.3f}  [{c['year']}] {c['doc_title']:<19} "
                  f"| {c['section'][:42]:<42} | p.{c['page']:<3}{mark}")
        if gold_id:
            print(f"  strict@5: {'HIT - current 2025 passage retrieved' if found else 'MISS'}")
    print("=" * 96 + "\n")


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
