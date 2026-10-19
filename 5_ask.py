"""
Step 5: Ask questions. Retrieval (config D) + a grounded, cited answer.

  python 5_ask.py                      -> interactive loop
  python 5_ask.py "your question"      -> single question

Reads: chunks.json, embeddings.npy, .env (GEMINI_API_KEY)
"""

import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

CHUNKS_FILE = Path("chunks.json")
EMB_FILE = Path("embeddings.npy")

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GEMINI_MODEL = "gemini-3.5-flash"

K = 5
CANDIDATES = 25
RRF_K = 60
RECENCY_WEIGHT = 0.15

ANSWER_PROMPT = """You answer questions about RBI Master Circulars for
co-operative banks, using ONLY the passages provided.

Rules:
- Use only what the passages state. Do not add outside knowledge.
- After each claim, cite the passage in square brackets, e.g. [P2].
- Prefer the most recent year when passages conflict, and say so explicitly.
- If the passages do not contain the answer, reply exactly:
  "The retrieved passages do not contain this information."

QUESTION: {question}

PASSAGES:
{passages}

Answer in under 150 words."""


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class Retriever:
    def __init__(self):
        self.chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
        self.emb = np.load(EMB_FILE)
        print(f"loaded {len(self.chunks)} chunks")
        self.bm25 = BM25Okapi([tokenize(c["embed_text"]) for c in self.chunks])
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.cross_encoder = CrossEncoder(RERANK_MODEL)

    def search(self, query):
        qvec = self.embedder.encode([query], normalize_embeddings=True,
                                    convert_to_numpy=True)[0]
        dense = np.argsort(-(self.emb @ qvec))[:CANDIDATES]
        sparse = np.argsort(-self.bm25.get_scores(tokenize(query)))[:CANDIDATES]

        fused = np.zeros(len(self.chunks))
        for ranking in (dense, sparse):
            for rank, idx in enumerate(ranking):
                fused[idx] += 1.0 / (RRF_K + rank + 1)
        cand = list(np.argsort(-fused)[:CANDIDATES])

        pairs = [(query, self.chunks[i]["embed_text"]) for i in cand]
        scores = np.asarray(self.cross_encoder.predict(pairs), dtype="float64")

        lo, hi = scores.min(), scores.max()
        norm = (scores - lo) / (hi - lo) if hi > lo else np.zeros_like(scores)
        years = np.array([self.chunks[i]["year"] for i in cand], dtype="float64")
        y_lo, y_hi = years.min(), years.max()
        recency = (years - y_lo) / (y_hi - y_lo) if y_hi > y_lo else np.zeros_like(years)

        order = np.argsort(-(norm + RECENCY_WEIGHT * recency))
        return [self.chunks[cand[i]] for i in order[:K]]


def format_passages(hits):
    blocks = []
    for n, c in enumerate(hits, start=1):
        blocks.append(
            f"[P{n}] ({c['year']}) {c['doc_title']} | {c['section']} | p.{c['page']}\n"
            f"{c['text']}"
        )
    return "\n\n".join(blocks)


def answer(client, question, hits):
    prompt = ANSWER_PROMPT.format(question=question, passages=format_passages(hits))
    resp = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
    return (resp.text or "").strip()


def show(question, hits, text):
    print("\n" + "=" * 72)
    print("ANSWER")
    print("=" * 72)
    print(text)
    print("\n" + "-" * 72)
    print("SOURCES")
    print("-" * 72)
    for n, c in enumerate(hits, start=1):
        print(f"  [P{n}] ({c['year']}) {c['doc_title']} | {c['section'][:44]} | p.{c['page']}")
    print("=" * 72)


def main():
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("GEMINI_API_KEY not found - check your .env file")

    from google import genai
    client = genai.Client(api_key=api_key)

    retriever = Retriever()

    if len(sys.argv) > 1:
        q = " ".join(sys.argv[1:])
        hits = retriever.search(q)
        show(q, hits, answer(client, q, hits))
        return

    print("\nAsk a question, or 'q' to quit.\n")
    while True:
        try:
            q = input("question > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() == "q":
            break
        hits = retriever.search(q)
        try:
            show(q, hits, answer(client, q, hits))
        except Exception as exc:
            print(f"\nAPI error: {str(exc)[:120]}")
            print("Retrieval still worked - top sources:")
            for n, c in enumerate(hits, start=1):
                print(f"  [P{n}] ({c['year']}) {c['doc_title']} | {c['section'][:44]}")


if __name__ == "__main__":
    main()