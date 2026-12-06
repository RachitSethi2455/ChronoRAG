# RBI Circular Retrieval Benchmark

[![Reproduce results](https://github.com/RachitSethi2455/ChronoRAG/actions/workflows/evaluate.yml/badge.svg)](https://github.com/RachitSethi2455/ChronoRAG/actions/workflows/evaluate.yml)

A retrieval-augmented QA system over RBI Master Circulars, built around a
measured retrieval benchmark rather than a demo chatbot.

The interesting problem here is not generation. It is that regulatory corpora
contain **multiple versions of the same document**, and standard dense retrieval
cannot tell which one is currently in force.

---

## Results

Evaluated on 16 question–passage pairs (LLM-drafted, reviewed by hand), k = 5.

| Configuration | Recall@5 | strict@5 | MRR |
|---|---|---|---|
| A — dense only (baseline) | 0.875 | 0.625 | 0.474 |
| B — + BM25 hybrid (RRF) | 0.875 | 0.688 | 0.502 |
| C — + cross-encoder rerank | 0.875 | 0.750 | 0.466 |
| D — + recency-aware ranking | 0.875 | **0.812** | **0.661** |

- **Recall@5** — correct section retrieved, any year. Measures topical retrieval.
- **strict@5** — correct section *and* the current (2025) version. Measures version disambiguation.

**strict@5 improved from 0.625 to 0.812 (+18.7 points); MRR from 0.474 to 0.661.**

### The main finding

Recall@5 is flat at 0.875 across every configuration. Dense retrieval already
located the correct section in 87.5% of cases from the baseline onward — topical
retrieval was never the bottleneck.

Every gain came from **selecting the correct version of a section that had
already been found**. In a corpus holding three near-identical copies of each
circular, the hard problem is disambiguation, not search.

This is visible directly in the raw similarity scores. For the query
*"What margin is required on guarantees issued by banks?"*, the top three hits
were the same section from three different years with **identical cosine scores
of 0.703**. Dense similarity has no basis for preferring the current version;
the ordering is effectively arbitrary.

---

## Corpus

18 PDFs from RBI's Co-operative Banking Master Circulars — 6 titles, each
published in 2023, 2024 and 2025. Annual reissues of the same title make
supersession pairs available as ground truth without manual labelling.

### Curation

Two of the six titles were removed after inspecting parsed output:

| Document | Reason for exclusion |
|---|---|
| Capital Regulations | ~290-page Basel III annex; 57% of all chunks, predominantly tables |
| Lead Bank Scheme | District-wise bank mapping table; 43% of the remainder |

Flattened table rows carry no retrievable semantics, and leaving them in would
have meant the benchmark measured table-fragment retrieval rather than
regulatory retrieval.

**2,769 raw chunks → 668 curated chunks** across 4 documents × 3 years.

---

## Pipeline

How every step works, with its formulas and one benchmark question traced through all
of them: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (also as a
[PDF](docs/ARCHITECTURE.pdf)).

### 1. Parsing and chunking (`1_parse_chunk.py`)

PyMuPDF extraction, split on numbered section headings, ~350-word chunks with
50-word overlap.

Heading detection required tightening: a regex matching leading digits also
matched body text such as *"30 per cent of the total assets..."* and footnote
markers such as *"265 Please refer to Footnote 247"*. Final rule requires a
section-shaped number (multi-level, or 1–99), a capitalised first word, and no
sentence break inside the line.

Each chunk stores `year`, `doc_title`, `section`, `page`, and an `embed_text`
field in which the document title and section heading are **prepended to the
chunk body before embedding**. A bare chunk reading *"the ceiling shall not
exceed 30 per cent"* is close to unretrievable; with its document and section
context attached, it is findable.

### 2. Indexing (`2_build_index.py`)

`all-MiniLM-L6-v2`, 668 × 384 float32, L2-normalised so cosine similarity is a
dot product.

**No vector database.** At 668 chunks, brute-force NumPy search is
sub-millisecond and an ANN index would add operational complexity for no
measurable gain.

### 3. Evaluation set (`3_make_evalset.py`)

16 question–passage pairs, stratified across all four documents.

Questions are written **only against 2025 chunks**. Because the 2023 and 2024
documents contain near-identical text, a question drawn from an older chunk
would have a genuinely ambiguous gold answer. Anchoring on the current version
turns the older copies into hard distractors and makes strict@5 meaningful.

The questions were drafted from 2025 passages by the LLM-assisted generator
(`3_make_evalset.py`, Gemini) and every draft was reviewed by hand
(`3_make_evalset.py --review`): 16 of 20 drafts were kept, 4 rejected.
`3b_write_evalset.py` is an alternative tool for writing questions by hand.

### 4. Retrieval evaluation (`4_evaluate.py`)

- **BM25 + dense fusion** via reciprocal rank fusion (k = 60). BM25 recovers
  exact tokens — circular numbers, defined terms, percentages — that embeddings
  compress away.
- **Cross-encoder reranking** with `ms-marco-MiniLM-L-6-v2`: top 25 candidates
  scored with query and passage read jointly, then cut to 5. Too slow to run
  over the full corpus, hence the two-stage funnel.
- **Recency-aware ranking**: rerank scores are min-max normalised and a recency
  bonus of 0.15 is added. Deliberately small — it breaks near-ties toward the
  current version without overriding topical relevance.

---

## Limitations

- **n = 16.** Each question is worth 6.25 points, so the 18.7-point improvement
  represents three questions. Directionally sound, not statistically tight.
- Master Circulars carry appendices listing the circulars they consolidate.
  These parse as low-value reference clutter and occasionally surface as
  distractors.
- Corpus is small enough that indexing decisions are unconstrained; conclusions
  about retrieval architecture would not automatically transfer to a corpus
  orders of magnitude larger.
- Answer generation is not part of the evaluated pipeline; only retrieval is
  measured.
- **Tie sensitivity.** Identical copies of a passage receive exactly equal scores,
  and the order of exact ties can differ between machines. Over 100 random tie
  orders, Recall@5 never changed; strict@5 was stable for A, B and D but took
  0.688 or 0.750 for C; MRR ranged 0.35-0.53 (A), 0.34-0.56 (B) and 0.36-0.49 (C).
  Config D's metrics did not change at all: the recency bonus breaks the ties.

---

## Running it

```bash
python -m venv venv && venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python 1_parse_chunk.py      # PDFs  -> chunks.json
python 2_build_index.py      # chunks -> embeddings.npy
python 3_make_evalset.py     # draft questions (Gemini); --review to keep/reject -> eval_set.json
python 4_evaluate.py         # -> results.json, failures.json
python 5_ask.py              # grounded answers with citations (needs GEMINI_API_KEY in .env)

python diagnostics/edition_similarity.py   # edition-similarity diagnostic
python demo_search.py "your question"      # live top-5 retrieval for Configs A-D
streamlit run app.py                       # web demo: cited answer first, then Configs A-D side by side
```

`app.py` opens in the browser. Type a question (or click an example), or pick one of the
16 benchmark questions. The answer comes first: a cited answer from Config D's top 5
(or A, B or C, or two configurations side by side), with every citation tagged with its
passage's edition year (needs `GROQ_API_KEY` in `.env`). Below it the page shows how the
passages were chosen: the top 5 of Configs A-D side by side with year, section, page and
score, question words highlighted in the passage text, every score Config D used for its
25 candidates and, for a benchmark question, the gold passage's rank at each stage. A
slider in the sidebar changes Config D's recency weight live. Retrieval follows
`demo_search.py` step for step (same top 5 for every benchmark question); the answer uses
`5b_ask_groq.py`'s call unchanged. Run it from this folder so `.streamlit/config.toml` is
picked up.

`demo_search.py` shows the top 5 passages from each configuration with their
edition year, section and page. `--q N` runs benchmark question N and marks its
gold passage; `--list` lists all 16 questions; with no arguments it runs
interactively.

Place source PDFs in `data/pdfs/` named `YYYY_topic_name.pdf`.

---

## Files

| File | Purpose |
|---|---|
| `1_parse_chunk.py` | PDF parsing, section detection, chunking |
| `2_build_index.py` | Embedding and dense index |
| `3_make_evalset.py` | LLM-assisted question generation + review CLI |
| `3b_write_evalset.py` | Hand-authoring tool for the eval set |
| `4_evaluate.py` | Four-configuration retrieval evaluation |
| `results.json` | Metrics table |
| `failures.json` | Missed queries, for error analysis |
| `5_ask.py` | Retrieval (config D) + grounded, cited answer with Gemini |
| `demo_search.py` | Live retrieval demo, top 5 for Configs A-D |
| `app.py` | Streamlit web demo: cited Groq answer first, then Configs A-D side by side with scores and a recency-weight slider |
| `diagnostics/edition_similarity.py` | How similar successive editions are; the 0.703 score tie |
| `5b_ask_groq.py` | Same as 5_ask.py but answers with Groq; `--eval` answers and grades all 16 questions |
| `analysis/run_analysis.py` | Tie robustness, recency-weight sweep, baselines, per-question errors |
| `analysis/make_charts.py` | Charts for the report and slides (`analysis/charts/`) |
| `requirements.txt` | Python dependencies |
| `docs/ChronoRAG_SRS.pdf` | Software Requirements Specification |
| `docs/ARCHITECTURE.md` | Architecture, working and maths of every file, with a worked example |
| `docs/ARCHITECTURE.pdf` | The same document as a PDF |

---

## End-term analysis

`python analysis/run_analysis.py 30` re-runs every configuration under 30 random
orders of exactly tied scores and adds simple baselines. Mean strict@5 (min-max):

| Method | strict@5 | MRR |
|---|---|---|
| A dense | 0.625 | 0.444 (0.361-0.502) |
| B + BM25 | 0.688 | 0.466 (0.369-0.552) |
| C + re-ranker | 0.713 (0.688-0.750) | 0.435 (0.370-0.495) |
| **D + recency (0.15)** | **0.812** | **0.661** |
| Year only breaks exact ties | 0.750 | 0.507 |
| Latest edition only (re-ranker) | 0.875 | 0.708 |

Recency weights 0.025-0.15 give 0.812 and weights >= 0.2 give 0.875. A
latest-edition-only index does as well as D here because every benchmark question
asks about the current rule; questions about older or changed clauses are needed to
tell the two apart.

### Answer generation

`python 5b_ask_groq.py --eval` answers all 16 questions from Config A and Config D
passages with Groq (`openai/gpt-oss-120b`, set `GROQ_API_KEY` in `.env`) and grades
each answer against the gold passage with the same model:

| | Config A passages | Config D passages |
|---|---|---|
| Correct | 13 | 14 |
| Incorrect | 0 | 0 |
| Declined (not in passages) | 3 | 2 |

No answer was wrong: when the passages lack the information the generator refuses.
Config D retrieves the gold 2025 passage for 13 questions against 10 for Config A,
but answers improve by only one question, because older editions often carry the
same text. Results: `analysis/answers_groq.json`.

## Run it in the cloud

- **GitHub Actions** (`.github/workflows/evaluate.yml`): on every push, rebuilds the
  index, re-runs the evaluation, the diagnostic and the demo, and checks the
  tie-stable metrics against the committed `results.json`. Results appear in the
  run summary under the **Actions** tab; **Run workflow** starts it by hand.
- **GitHub Codespaces** (`.devcontainer/`): **Code -> Codespaces -> Create codespace**
  opens the repo in a browser with everything installed and the index built (the
  first start takes a few minutes). Then run `python demo_search.py`. For
  `5_ask.py`, add `GEMINI_API_KEY` as a Codespaces secret.
