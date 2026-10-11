"""
Diagnostic: how similar are successive editions of the same circular?

For every chunk in the 2025 edition, find the most similar chunk of the same
title in an older edition and record the character-level text similarity
(difflib ratio, 1.0 = identical). Also prints the dense-score tie for the
reference query used in the smoke test.

  python diagnostics/edition_similarity.py      (run from the repo root)

Reads   : chunks.json, embeddings.npy
Writes  : diagnostics/edition_similarity.json
"""

import difflib
import json
import statistics
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

CHUNKS_FILE = Path("chunks.json")
EMB_FILE = Path("embeddings.npy")
OUT_FILE = Path("diagnostics/edition_similarity.json")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CURRENT_YEAR = 2025
OLDER_YEARS = [2024, 2023]
SHORTLIST = 3              # exact ratio is computed on the best few quick matches
TIE_QUERY = "What margin is required on guarantees issued by banks?"


def ratio(a, b):
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def quick(a, b):
    return difflib.SequenceMatcher(None, a, b, autojunk=False).quick_ratio()


def best_match(text, candidates):
    """Highest exact similarity of `text` to any candidate chunk text."""
    shortlist = sorted(candidates, key=lambda c: -quick(text, c))[:SHORTLIST]
    return max(ratio(text, c) for c in shortlist)


def main():
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    by_edition = {}
    for c in chunks:
        by_edition.setdefault((c["doc_slug"], c["year"]), []).append(c["text"])

    current = [c for c in chunks if c["year"] == CURRENT_YEAR]
    report = {"current_year": CURRENT_YEAR, "n_current_chunks": len(current), "against": {}}

    print(f"{len(current)} chunks in the {CURRENT_YEAR} edition\n")
    for year in OLDER_YEARS:
        sims = [best_match(c["text"], by_edition[(c["doc_slug"], year)]) for c in current]
        row = {
            "identical": round(sum(s >= 0.9999 for s in sims) / len(sims), 3),
            "at_least_95": round(sum(s >= 0.95 for s in sims) / len(sims), 3),
            "at_least_99": round(sum(s >= 0.99 for s in sims) / len(sims), 3),
            "median": round(statistics.median(sims), 4),
        }
        report["against"][str(year)] = row
        print(f"vs {year}: identical {row['identical']:.1%}   >=95% {row['at_least_95']:.1%}   "
              f"median {row['median']:.3f}")

    # the identical-score tie seen in the smoke test
    emb = np.load(EMB_FILE)
    model = SentenceTransformer(MODEL_NAME)
    qv = model.encode([TIE_QUERY], normalize_embeddings=True, convert_to_numpy=True)[0]
    scores = emb @ qv
    top = np.argsort(-scores)[:3]
    report["tie_example"] = {
        "query": TIE_QUERY,
        "top3": [{"year": chunks[i]["year"], "section": chunks[i]["section"],
                  "score": round(float(scores[i]), 4)} for i in top],
    }
    print(f"\nQ: {TIE_QUERY}")
    for i in top:
        print(f"  {scores[i]:.4f}  [{chunks[i]['year']}] {chunks[i]['section'][:50]}")

    OUT_FILE.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nsaved {OUT_FILE}")


if __name__ == "__main__":
    main()
