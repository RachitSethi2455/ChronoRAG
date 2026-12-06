"""
Web demo: ask a question, get a grounded answer with citations first, then see how
Configs A-D ranked the chunks the answer came from.

  streamlit run app.py          (from the ChronoRAG folder)

Retrieval runs the same steps, models, index and settings as demo_search.py and
4_evaluate.py (it gives the same top 5 for every benchmark question), and also keeps
each stage's scores so the page can show them; the recency weight of Config D can be
changed in the sidebar. The answer uses 5_ask.py's prompt and 5b_ask_groq.py's Groq
call, unchanged.

Reads   : chunks.json, embeddings.npy, eval_set.json, results.json, .env (GROQ_API_KEY)
"""

import importlib
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)                          # the pipeline scripts use paths relative to the repo root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import streamlit as st

st.set_page_config(page_title="ChronoRAG", layout="wide")

demo = importlib.import_module("demo_search")      # models, index and settings of Configs A-D
groq = importlib.import_module("5b_ask_groq")      # Groq call + 5_ask.py's answer prompt

CURRENT_YEAR = demo.CURRENT_YEAR
K, CANDIDATES = demo.K, demo.CANDIDATES
CONFIGS = {
    "A": ("Dense only", "MiniLM embeddings, cosine similarity"),
    "B": ("+ BM25 (RRF)", "Keyword search fused with dense by rank"),
    "C": ("+ Re-ranker", f"Cross-encoder re-scores the top {CANDIDATES}"),
    "D": ("+ Recency", "Re-ranker score + weight × edition recency"),
}
EXAMPLES = [
    "What margin is required on guarantees issued by banks?",
    "When should an account be classified as a non-performing asset?",
    "What provision is required for sub-standard assets?",
    "How should banks reset floating interest rates on EMI based housing loans?",
]
MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|$~<>:])")
# question words are rare in circular text (so BM25 rates them highly) but say nothing about the topic
QUESTION_WORDS = {"what", "when", "where", "which", "who", "whom", "whose", "how", "why", "can", "could",
                  "does", "should", "must", "shall", "may", "its", "their", "are", "was", "were", "there",
                  "this", "that", "with", "for", "from", "into", "have", "has", "any", "all"}
CITE = re.compile(r"[\[【]\s*(P\d(?:\s*[,;]\s*P\d)*)\s*[\]】]")      # [P1], [P1, P4], 【P2】
ZERO_WIDTH = re.compile(r"[\u200b-\u200d\u2060\ufeff]")                    # models sometimes put these inside [P1]


def esc(text):
    """Show document text literally, not as Markdown."""
    return MD_SPECIAL.sub(r"\\\1", text)


# ----------------------------------------------------------------------
# cached loading and calls
# ----------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading the embedding model, re-ranker and BM25 index (first time only) ...")
def get_retriever():
    return demo.Retriever()


@st.cache_data
def load_json(name):
    return json.loads(Path(name).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False, max_entries=200)
def retrieve(query):
    """demo_search.Retriever.search, step for step, keeping every stage's scores."""
    r = get_retriever()
    qvec = r.model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
    dense_s = r.emb @ qvec
    bm25_s = r.bm25.get_scores(demo.tokenize(query))
    dense = np.argsort(-dense_s)
    sparse = np.argsort(-bm25_s)

    fused = np.zeros(len(r.chunks))
    for ranking in (dense[:CANDIDATES], sparse[:CANDIDATES]):
        for rank, idx in enumerate(ranking):
            fused[idx] += 1.0 / (demo.RRF_K + rank + 1)
    cand = list(np.argsort(-fused)[:CANDIDATES])

    logits = np.asarray(r.cross_encoder.predict([(query, r.chunks[i]["embed_text"]) for i in cand]),
                        dtype="float64")
    order = np.argsort(-logits)
    return {
        "dense": [int(i) for i in dense], "sparse": [int(i) for i in sparse],
        "dense_s": dense_s.tolist(), "bm25_s": bm25_s.tolist(),
        "rrf": {int(i): float(fused[i]) for i in cand}, "cand": [int(i) for i in cand],
        "reranked": [int(cand[i]) for i in order], "logits": logits[order].tolist(),
    }


def apply_recency(res, weight):
    """Config D: min-max re-ranker score + weight × min-max year (as in 4_evaluate.py)."""
    s = np.array(res["logits"])
    lo, hi = s.min(), s.max()
    norm = (s - lo) / (hi - lo) if hi > lo else np.zeros_like(s)
    years = np.array([chunks[i]["year"] for i in res["reranked"]], dtype="float64")
    y_lo, y_hi = years.min(), years.max()
    recency = (years - y_lo) / (y_hi - y_lo) if y_hi > y_lo else np.zeros_like(years)
    final = norm + weight * recency
    order = np.argsort(-final)
    rows = [{"i": res["reranked"][j], "logit": s[j], "norm": norm[j], "recency": recency[j], "final": final[j]}
            for j in order]
    return [r["i"] for r in rows], rows


@st.cache_data(show_spinner=False, max_entries=100)
def generate_answer(query, idxs, model):
    hits = [get_retriever().chunks[i] for i in idxs]
    return groq.answer(query, hits, model)


def groq_key_found():
    try:
        groq.load_env()                 # reads .env; exits if GROQ_API_KEY is missing
        return True
    except SystemExit:
        return False


# ----------------------------------------------------------------------
# display helpers
# ----------------------------------------------------------------------

def key_terms(query):
    """Question words that carry weight in BM25 (rare enough to matter), for highlighting."""
    idf = retriever.bm25.idf
    return sorted({t for t in demo.tokenize(query)
                   if len(t) > 2 and t not in QUESTION_WORDS and idf.get(t, 0) > 1.2}, key=len, reverse=True)


def highlight(text, terms):
    out = esc(text)
    if terms:
        pat = re.compile(r"(?<![A-Za-z0-9])(" + "|".join(map(re.escape, terms)) + r")(?![A-Za-z0-9])", re.I)
        out = pat.sub(lambda m: f":orange-background[{m.group(1)}]", out)
    return out


def year_badge(year):
    return f":blue-badge[{year}]" if year == CURRENT_YEAR else f":gray-badge[{year} · older edition]"


def cited_numbers(text, n_hits):
    return sorted({int(n) for m in CITE.finditer(text) for n in re.findall(r"P(\d)", m.group(1))
                   if 1 <= int(n) <= n_hits})


def with_badges(text, hits):
    """Answer text with each [Pn] shown as a badge carrying the passage's edition year."""
    def badge(m):
        out = []
        for n in (int(x) for x in re.findall(r"P(\d)", m.group(1))):
            if 1 <= n <= len(hits):
                y = hits[n - 1]["year"]
                out.append(f":{'blue' if y == CURRENT_YEAR else 'gray'}-badge[P{n} · {y}]")
            else:
                out.append(f"[P{n}]")
        return " ".join(out)
    return CITE.sub(badge, text.replace("$", "\\$"))


def show_answer(letter, idxs, text, terms):
    hits = [chunks[i] for i in idxs]
    st.markdown(f"**Config {letter} · {CONFIGS[letter][0]}**")
    if isinstance(text, Exception):
        st.error(f"Groq request failed: {text}")
        return
    text = ZERO_WIDTH.sub("", text)
    if groq.REFUSAL in text:
        st.warning(f"The Config {letter} passages do not contain the answer.")
    st.markdown(with_badges(text, hits))

    cited = cited_numbers(text, len(hits))
    cited_years = {hits[n - 1]["year"] for n in cited}
    if cited and CURRENT_YEAR not in cited_years:
        st.warning(f"This answer cites only older editions; the {CURRENT_YEAR} text may differ.")
    elif cited:
        st.caption(f"Cites {len(cited)} of the {len(hits)} passages, "
                   f"including the {CURRENT_YEAR} edition.")

    st.caption("Sources: open one to read the passage (question words highlighted)")
    for n, (i, c) in enumerate(zip(idxs, hits), start=1):
        mark = "✔ " if n in cited else ""
        label = (f"{mark}**P{n}** · {c['year']} · {esc(c['doc_title'])} · "
                 f"{esc(c['section'][:60])} · p.{c['page']}")
        with st.expander(label):
            st.markdown(year_badge(c["year"]))
            st.markdown(highlight(c["text"], terms))


# ----------------------------------------------------------------------
# page: setup and sidebar
# ----------------------------------------------------------------------

try:
    retriever = get_retriever()
except SystemExit as exc:               # demo_search exits when embeddings.npy is missing
    st.error(str(exc))
    st.stop()

chunks = retriever.chunks
evalset = load_json("eval_set.json")
results = load_json("results.json")
key_ok = groq_key_found()
model = os.getenv("GROQ_MODEL", groq.DEFAULT_MODEL)

with st.sidebar:
    st.header("ChronoRAG")
    st.write(f"Version-aware retrieval over RBI Master Circulars for co-operative banks: "
             f"{len(chunks)} chunks from 4 titles in their 2023, 2024 and 2025 editions.")

    st.subheader("Try it")
    weight = st.slider(
        "Recency weight in Config D", 0.0, 1.0, float(demo.RECENCY_WEIGHT), 0.025,
        help=f"final = normalised re-ranker score + weight × recency. {demo.RECENCY_WEIGHT} is the "
             "evaluated setting; 0 gives Config C; 1 makes the edition count as much as relevance.",
    )
    if weight != demo.RECENCY_WEIGHT:
        st.caption(f"Config D now uses {weight:g} (evaluated: {demo.RECENCY_WEIGHT}). "
                   "The benchmark table below is for the evaluated setting.")

    st.subheader(f"Benchmark (n = {results['n']}, k = {results['k']})")
    st.markdown("| | Recall@5 | strict@5 | MRR |\n|---|---|---|---|\n" + "\n".join(
        f"| **{r['config'][0]}** | {r['recall_at_5_lenient']:.3f} | {r['recall_at_5_strict']:.3f} | {r['mrr']:.3f} |"
        for r in results["rows"]))
    st.caption("Recall@5: right section, any edition. strict@5: the exact 2025 gold passage.")

    st.subheader("Legend")
    st.markdown(
        f":blue-badge[{CURRENT_YEAR}] current edition  \n"
        ":gray-badge[2023 · older edition] superseded copy  \n"
        ":blue-badge[P1 · 2025] citation in the answer, with the passage's year  \n"
        ":green[**✔ gold passage**] the benchmark's correct chunk  \n"
        ":orange[same section as gold] right section, other chunk or edition  \n"
        ":orange-background[term] question word found in the passage"
    )
    st.caption(f"Answers: Groq, {model}" if key_ok else "Answers off: no GROQ_API_KEY in .env")

# ----------------------------------------------------------------------
# page: question
# ----------------------------------------------------------------------

st.title("ChronoRAG")
st.caption("Regulators reissue the same circular every year. Ask a question: you get an answer "
           "with citations, then see how each retrieval configuration ranked the 2023, 2024 "
           "and 2025 copies of the same rule.")


def use_example():
    st.session_state["q"] = st.session_state["example"]
    st.session_state["example"] = None


gold = None
mode = st.segmented_control("Question type", ["Ask your own", "Benchmark question"],
                            default="Ask your own", key="mode", label_visibility="collapsed") or "Ask your own"
if mode == "Benchmark question":
    n = st.selectbox(
        "Benchmark question", range(1, len(evalset) + 1), index=1,
        format_func=lambda n: f"Q{n} · {evalset[n - 1]['gold_doc']} · {evalset[n - 1]['question']}",
    )
    gold = evalset[n - 1]
    query = gold["question"]
else:
    query = st.text_input("Your question", key="q",
                          placeholder="Type a question about the circulars and press Enter").strip()
    st.pills("Or try an example", EXAMPLES, key="example", on_change=use_example)
    if not query:
        st.stop()

terms = key_terms(query)
gold_i = next((i for i, c in enumerate(chunks) if gold and c["chunk_id"] == gold["gold_chunk_id"]), None)

# ----------------------------------------------------------------------
# page: retrieve and answer first (the chunks are shown afterwards)
# ----------------------------------------------------------------------

ctl_left, ctl_right = st.columns([3, 2], vertical_alignment="bottom")
with ctl_left:
    answer_from = st.segmented_control(
        "Answer from the top 5 of", list(CONFIGS), default="D", key="answer_from",
        format_func=lambda l: f"{l} · {CONFIGS[l][0]}",
        help="The answer may use only these five passages and must cite them as [P1]-[P5].",
    ) or "D"
other = "A" if answer_from != "A" else "D"
with ctl_right:
    compare = st.toggle(f"Also answer from Config {other}, side by side", key="compare")

with st.status("Retrieving and answering ...", expanded=False) as status:
    t0 = time.perf_counter()
    res = retrieve(query)
    d_top, d_rows = apply_recency(res, weight)
    runs = {"A": res["dense"][:K], "B": res["cand"][:K], "C": res["reranked"][:K], "D": d_top[:K]}
    t_ret = time.perf_counter() - t0
    st.write(f"1. Dense search: {len(chunks)} chunks scored by cosine, top {CANDIDATES} kept")
    st.write(f"2. BM25 keyword search: {len(chunks)} chunks scored, top {CANDIDATES} kept")
    st.write(f"3. Reciprocal rank fusion (k = {demo.RRF_K}): {CANDIDATES} candidates")
    st.write(f"4. Cross-encoder re-ranker: {CANDIDATES} question–passage pairs scored")
    st.write(f"5. Recency: weight {weight:g}, top {K} kept ({t_ret:.2f} s for steps 1-5)")

    answers = {}
    if key_ok:
        for letter in [answer_from] + ([other] if compare else []):
            t1 = time.perf_counter()
            try:
                answers[letter] = generate_answer(query, tuple(runs[letter]), model)
            except (SystemExit, Exception) as exc:   # 5b_ask_groq exits on rate limits and bad model names
                answers[letter] = exc
            st.write(f"6. Groq ({model}) answered from Config {letter}'s top {K} "
                     f"({time.perf_counter() - t1:.2f} s)")
    else:
        st.write("6. Answer skipped: no GROQ_API_KEY in .env")
    status.update(label=f"Done in {time.perf_counter() - t0:.1f} s · open to see the steps",
                  state="complete", expanded=False)

st.subheader("Answer")
if not key_ok:
    st.info("Add a line `GROQ_API_KEY=...` to the .env file in the ChronoRAG folder to generate answers. "
            "The retrieved chunks are below.")
else:
    shown = [answer_from] + ([other] if compare else [])
    for col, letter in zip(st.columns(len(shown), gap="large"), shown):
        with col:
            show_answer(letter, runs[letter], answers[letter], terms)

# ----------------------------------------------------------------------
# page: how the passages were chosen
# ----------------------------------------------------------------------

st.divider()
st.subheader("How the passages were chosen")

if gold:
    st.markdown(f"**Where the gold passage ranks at each stage** · {gold['gold_doc']} · "
                f"{esc(gold['gold_section'][:70])} ({CURRENT_YEAR}, {gold['gold_chunk_id']})")
    stages = [
        ("Dense (A)", res["dense"]), ("BM25", res["sparse"]), ("RRF (B)", res["cand"]),
        ("Re-ranker (C)", res["reranked"]), (f"Recency (D, {weight:g})", d_top),
    ]
    for col, (label, order) in zip(st.columns(len(stages)), stages):
        with col:
            rank = order.index(gold_i) + 1 if gold_i in order else None
            st.metric(label, f"#{rank}" if rank else f"not in top {CANDIDATES}")
            if rank and rank <= K:
                st.badge("in the top 5", color="green")
            else:
                st.badge("outside the top 5", color="red")

tab_names = ["Top 5 per configuration", f"Config D scores for all {CANDIDATES} candidates"]
if gold:
    tab_names.append("Gold passage")
tabs = st.tabs(tab_names)

d_score = {r["i"]: r for r in d_rows}
logit_of = dict(zip(res["reranked"], res["logits"]))

with tabs[0]:
    for col, (letter, idxs) in zip(st.columns(4), runs.items()):
        title, desc = CONFIGS[letter]
        with col:
            st.markdown(f"#### {letter} · {title}")
            st.caption(desc.replace("weight", f"{weight:g}") if letter == "D" else desc)
            used = letter in answers
            cited = (cited_numbers(ZERO_WIDTH.sub("", answers[letter]), K)
                     if used and isinstance(answers[letter], str) else [])
            if used:
                st.badge("used for the answer", color="violet", icon=":material/chat:")
            older = sum(chunks[i]["year"] != CURRENT_YEAR for i in idxs)
            summary = f"{older} of {len(idxs)} from older editions"
            if gold:
                ids = [chunks[i]["chunk_id"] for i in idxs]
                keys = [f"{chunks[i]['doc_slug']}||{chunks[i]['section']}" for i in idxs]
                if gold["gold_chunk_id"] in ids:
                    summary = f"✅ strict@5 hit, gold at rank {ids.index(gold['gold_chunk_id']) + 1}  \n{summary}"
                elif gold["gold_section_key"] in keys:
                    summary = f"❌ strict@5 miss, section found  \n{summary}"
                else:
                    summary = f"❌ strict@5 miss, section missed  \n{summary}"
            st.markdown(summary)

            for rank, i in enumerate(idxs, start=1):
                c = chunks[i]
                tags = [year_badge(c["year"])]
                if gold and i == gold_i:
                    tags.append(":green[**✔ gold passage**]")
                elif gold and f"{c['doc_slug']}||{c['section']}" == gold["gold_section_key"]:
                    tags.append(":orange[same section as gold]")
                if rank in cited:
                    tags.append(f":violet-badge[cited as P{rank}]")
                score = {"A": f"cosine {res['dense_s'][i]:.4f}",
                         "B": f"RRF {res['rrf'][i]:.5f}",
                         "C": f"re-ranker logit {logit_of[i]:+.3f}",
                         "D": f"final {d_score[i]['final']:.3f}"}[letter]
                with st.container(border=True):
                    st.markdown(f"**{rank}.** " + " ".join(tags) + "  \n"
                                f"{esc(c['doc_title'])} · {esc(c['section'][:70])} · p.{c['page']}")
                    st.caption(score)
                    with st.expander("Passage text"):
                        st.markdown(highlight(c["text"], terms))

with tabs[1]:
    st.caption(f"Config D sorts the {CANDIDATES} re-ranked candidates by final = normalised re-ranker "
               f"score + {weight:g} × recency. Both are min-max scaled over these {CANDIDATES}, so the "
               "newest year present gets recency 1 and the oldest 0. Move the slider in the sidebar to "
               "see the order change.")
    table = []
    for rank, r in enumerate(d_rows, start=1):
        c = chunks[r["i"]]
        row = {
            "D rank": rank,
            "Year": str(c["year"]),
            "Title · section": f"{c['doc_title']} · {c['section'][:50]}",
            "Final": r["final"],
            "Re-ranker logit": r["logit"],
            "Normalised": r["norm"],
            "Recency": r["recency"],
            "RRF": res["rrf"][r["i"]],
            "Dense rank": res["dense"].index(r["i"]) + 1,
            "BM25 rank": res["sparse"].index(r["i"]) + 1,
        }
        if gold:
            row = {"Gold": "✔" if r["i"] == gold_i else "", **row}
        table.append(row)
    st.dataframe(
        table, hide_index=True, height=36 * (len(table) + 1) + 3,
        column_config={
            "Gold": st.column_config.TextColumn(width=45),
            "D rank": st.column_config.NumberColumn(width=60),
            "Year": st.column_config.TextColumn(width=50),
            "Title · section": st.column_config.TextColumn(width=260),
            "Final": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0 + weight, format="%.3f",
                                                     help="normalised + weight × recency", width=110),
            "Re-ranker logit": st.column_config.NumberColumn(format="%+.3f", width=95),
            "Normalised": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f",
                                                          help="min-max scaled re-ranker logit", width=105),
            "Recency": st.column_config.NumberColumn(format="%.1f", help="min-max scaled year", width=70),
            "RRF": st.column_config.NumberColumn(format="%.5f", help="Config B's fused score", width=80),
            "Dense rank": st.column_config.NumberColumn(width=80),
            "BM25 rank": st.column_config.NumberColumn(width=75),
        },
    )

if gold:
    with tabs[2]:
        st.markdown(f"{year_badge(CURRENT_YEAR)} **{esc(gold['gold_doc'])}** · "
                    f"{esc(gold['gold_section'])} · `{gold['gold_chunk_id']}`")
        st.markdown(highlight(gold["gold_text"], terms))
