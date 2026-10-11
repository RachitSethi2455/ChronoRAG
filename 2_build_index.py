"""
Step 2: Embed every chunk and save the dense index.

Reads   : chunks.json
Writes  : embeddings.npy   (float32, L2-normalised, row i == chunk i)
"""

import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

CHUNKS_FILE = Path("chunks.json")
EMB_FILE = Path("embeddings.npy")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 64

SMOKE_QUERIES = [
    "What is the ceiling on housing loans for urban co-operative banks?",
    "When should an account be classified as a non-performing asset?",
    "What margin is required on guarantees issued by banks?",
]


def load_chunks():
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    if not chunks:
        raise SystemExit("chunks.json is empty - run 1_parse_chunk.py first")
    return chunks


def build(chunks, model):
    texts = [c["embed_text"] for c in chunks]
    print(f"embedding {len(texts)} chunks with {MODEL_NAME} ...")
    emb = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,   # lets us use a dot product as cosine
        convert_to_numpy=True,
    )
    return emb.astype("float32")


def smoke_test(chunks, emb, model):
    """Sanity check: do sensible chunks come back for obvious questions?"""
    print("\n" + "=" * 60)
    print("SMOKE TEST - dense retrieval, top 3 per query")
    print("=" * 60)
    for query in SMOKE_QUERIES:
        qv = model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        scores = emb @ qv                      # cosine, since both are normalised
        top = np.argsort(-scores)[:3]
        print(f"\nQ: {query}")
        for rank, i in enumerate(top, start=1):
            c = chunks[i]
            print(f"  {rank}. {scores[i]:.3f}  [{c['year']}] {c['doc_title']} | {c['section'][:38]}")
            print(f"     {c['text'][:105]}...")


def main():
    chunks = load_chunks()
    model = SentenceTransformer(MODEL_NAME)
    emb = build(chunks, model)

    np.save(EMB_FILE, emb)
    print(f"\nsaved {EMB_FILE}  shape={emb.shape}  dtype={emb.dtype}")
    print(f"size on disk: {EMB_FILE.stat().st_size / 1e6:.1f} MB")

    smoke_test(chunks, emb, model)

    print("\n" + "=" * 60)
    print("Check above: do the retrieved chunks actually relate to the")
    print("question? Note how many of the top hits are from 2023/2024")
    print("rather than 2025 - that is the superseded-version problem.")
    print("=" * 60)


if __name__ == "__main__":
    main()