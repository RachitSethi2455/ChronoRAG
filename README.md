# ChronoRAG

[![Reproduce results](https://github.com/RachitSethi2455/ChronoRAG/actions/workflows/evaluate.yml/badge.svg)](https://github.com/RachitSethi2455/ChronoRAG/actions/workflows/evaluate.yml)

**A recency-aware hybrid retrieval framework for version-conflicted regulatory corpora.**
Major Project, School of Computer Science, UPES Dehradun.

RBI reissues its Master Circulars every year. Each edition supersedes the last, but
most of the text is copied unchanged, so a document store holds several
near-identical copies of every rule and only one of them is in force. Standard
dense retrieval cannot tell them apart. ChronoRAG measures this problem with a
version-aware benchmark and addresses it step by step.

ChronoRAG is the **retrieval stage of a RAG (retrieval-augmented generation)
pipeline**. If the retriever hands a language model a superseded edition, even a
faithful generator gives a confident, cited, outdated answer, so this project
makes retrieval edition-aware first. The generator, which answers only from the
retrieved passages with citations, is planned for Weeks 11–12.

> **Status: mid-term (Week 6 of 12).** Phases 1–5 are complete and Phase 6 is in
> progress: the dense baseline (Config A) and the BM25 hybrid (Config B) are
> implemented and evaluated. Re-ranking and recency-aware ranking come next.

---

## Results so far

Evaluated on 16 hand-authored question–passage pairs, k = 5.

| Configuration | Recall@5 | strict@5 | MRR |
|---|---|---|---|
| A — dense only (baseline) | 0.875 | 0.625 | 0.474 |
| B — + BM25 hybrid (RRF) | 0.875 | 0.688 | 0.502 |

- **Recall@5** — a passage from the correct section is in the top 5, from any year. Measures topical retrieval.
- **strict@5** — the exact gold passage from the current (2025) edition is in the top 5. Measures version-correct retrieval.
- **MRR** — mean reciprocal rank of the gold 2025 passage within the top 5.

Topical retrieval already works: both configurations find the right section for
14 of 16 questions. The gap to strict@5 is about the edition. In the four Config A
questions where the section was found but the gold passage was not, older-edition
chunks took 15 of the 20 top-5 slots.

## Diagnostic: editions are near-identical

`diagnostics/edition_similarity.py` compares every 2025 chunk with its closest
chunk of the same title in an older edition (character-level similarity).

| Compared with | Identical | ≥ 95% similar | Median similarity |
|---|---|---|---|
| 2024 edition | 43.6% | 66.8% | 0.998 |
| 2023 edition | 28.2% | 59.1% | 0.992 |

For the query *"What margin is required on guarantees issued by banks?"* the top
three dense hits are section 1.1.7 *Deferred Payment Guarantees* from 2023, 2025
and 2024, all with a cosine score of **0.7031**. Similarity alone has no basis for
preferring the current edition.

---

## Corpus

18 PDFs from RBI's Co-operative Banking Master Circulars: 6 titles, each in the
2023, 2024 and 2025 editions. Two titles were excluded after inspecting the parsed
output:

| Document | Reason for exclusion |
|---|---|
| Capital Regulations | ~290-page Basel III annex; 57% of all chunks, mostly tables |
| Lead Bank Scheme | District-wise bank mapping table; 43% of the remainder |

**2,769 raw chunks → 668 curated chunks** across 4 titles × 3 years.

| Title | 2023 | 2024 | 2025 | Total |
|---|---|---|---|---|
| Guarantees | 19 | 19 | 19 | 57 |
| Housing Finance | 42 | 40 | 29 | 111 |
| Income Recognition | 80 | 88 | 90 | 258 |
| Prudential Norms | 79 | 81 | 82 | 242 |

## Pipeline

1. **Parsing and chunking** (`1_parse_chunk.py`) — PyMuPDF extraction, split on
   numbered section headings, ~350-word chunks with 50-word overlap. Chunks under
   40 words or with over 40% numeric tokens are dropped. The document title and
   section heading are prepended to each chunk (`embed_text`) before embedding.
2. **Indexing** (`2_build_index.py`) — `all-MiniLM-L6-v2`, 668 × 384 float32,
   L2-normalised. Brute-force NumPy search; no vector database is needed at this scale.
3. **Evaluation set** (`3b_write_evalset.py`) — 16 hand-authored questions, all
   written against 2025 passages so that older editions act as hard distractors.
   `3_make_evalset.py` is an LLM-assisted drafting tool with a human review step.
4. **Evaluation** (`4_evaluate.py`) — Config A (dense) and Config B (dense top 25 +
   BM25 top 25, fused with Reciprocal Rank Fusion, k = 60).

## Roadmap

| Weeks | Increment |
|---|---|
| 7 | Config C — cross-encoder re-ranking of the fused candidate pool |
| 8–9 | Config D — recency-aware ranking from edition year; weight tuning |
| 10–11 | Full ablation and error analysis; evaluation set expanded to 40+ questions |
| 11–12 | Query interface with edition provenance; grounded answers; final report |

## Running it

```bash
python -m venv venv && venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python 1_parse_chunk.py                    # PDFs   -> chunks.json   (needs data/pdfs/)
python 2_build_index.py                    # chunks -> embeddings.npy
python 3b_write_evalset.py                 # author eval_set.json
python 4_evaluate.py                       # -> results.json, failures.json
python diagnostics/edition_similarity.py   # -> diagnostics/edition_similarity.json
python demo_search.py "your question"      # live top-5 retrieval, Config A vs B
```

`demo_search.py` shows the top 5 passages from Config A and Config B for any
question, with each passage's edition year, section and page. `--q N` runs
benchmark question N and marks its gold passage; `--list` lists all 16; with no
arguments it runs interactively.

Place source PDFs in `data/pdfs/` named `YYYY_topic_name.pdf`. `chunks.json` is
committed, so steps 2 onward run without the PDFs.

## Run it in the cloud

- **GitHub Actions** (`.github/workflows/evaluate.yml`): on every push, rebuilds the
  index, re-runs the evaluation and the diagnostic, and fails if the metrics differ
  from the committed `results.json`. Results appear in the run summary under the
  **Actions** tab; it can also be started by hand with **Run workflow**.
- **GitHub Codespaces** (`.devcontainer/`): **Code → Codespaces → Create codespace**
  opens the repo in a browser with everything installed and the index built
  (first start takes a few minutes). Then run `python demo_search.py`.

## Files

| File | Purpose |
|---|---|
| `1_parse_chunk.py` | PDF parsing, section detection, chunking |
| `2_build_index.py` | Embedding, dense index, smoke test |
| `3_make_evalset.py` | LLM-assisted question drafting + review CLI |
| `3b_write_evalset.py` | Hand-authoring tool for the evaluation set |
| `4_evaluate.py` | Retrieval evaluation, Configs A and B |
| `diagnostics/edition_similarity.py` | Edition-similarity diagnostic |
| `demo_search.py` | Live retrieval demo: top 5 per configuration with edition year |
| `chunks.json` | 668 curated chunks with metadata |
| `eval_set.json` | 16 evaluation questions |
| `results.json` | Metrics table |
| `failures.json` | Config B strict@5 misses, for error analysis |
| `docs/` | Software Requirements Specification |

## Limitations

- n = 16: each question is worth 6.25 points, so small differences are not statistically reliable.
- The planned recency signal assumes the newest edition is authoritative; clauses deleted in a later edition are not modelled.
- Master Circular appendices listing consolidated circulars parse as low-value chunks and occasionally surface as distractors.
- Only retrieval is evaluated at this stage.

## Team

Nikhil Raj · Abhinav Dwivedi · Kritika Raghav · Rachit Sethi
Mentor: Dr. Santosh Panda, School of Computer Science, UPES
