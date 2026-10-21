"""
Step 5b: grounded, cited answers with Groq instead of Gemini.

Uses 5_ask.py's own retrieval (config D) and answer prompt unchanged; only the
LLM call goes to Groq's OpenAI-compatible API.

  python 5b_ask_groq.py "your question"      -> single question
  python 5b_ask_groq.py                      -> interactive loop
  python 5b_ask_groq.py --eval               -> answer all 16 benchmark questions with
                                                config A and config D retrieval, judge each
                                                answer against the gold 2025 passage

Reads   : chunks.json, embeddings.npy, eval_set.json, .env (GROQ_API_KEY, optional GROQ_MODEL)
Writes  : analysis/answers_groq.json (with --eval)
"""

import importlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import requests

ask = importlib.import_module("5_ask")          # retrieval + prompt exactly as in 5_ask.py

GROQ_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"
EVAL_FILE = Path("eval_set.json")
OUT_FILE = Path("analysis/answers_groq.json")
PAUSE_SECONDS = 2.5                             # stay under the free-tier request rate
REFUSAL = "do not contain this information"      # 5_ask.py prompt: exact reply when the answer is missing

JUDGE_PROMPT = """You are grading an answer about an RBI Master Circular.

REFERENCE PASSAGE (the current, 2025 edition - treat it as correct):
{gold}

QUESTION: {question}

ANSWER TO GRADE:
{answer}

Does the answer correctly answer the question according to the reference passage?
Reply with exactly one word:
CORRECT    - matches the reference passage
PARTIAL    - partly right, or right but missing a key condition
INCORRECT  - contradicts the reference passage
NO_ANSWER  - says the passages do not contain the information"""


def load_env():
    env = Path(".env")
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    if not os.getenv("GROQ_API_KEY"):
        raise SystemExit("GROQ_API_KEY not found - add it to .env")


def chat(prompt, model, temperature=0.0, retries=4):
    headers = {"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"}
    body = {"model": model, "temperature": temperature, "messages": [{"role": "user", "content": prompt}]}
    for attempt in range(retries):
        r = requests.post(f"{GROQ_URL}/chat/completions", headers=headers, json=body, timeout=60)
        if r.status_code == 429:
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code == 404 or (r.status_code == 400 and "model" in r.text.lower()):
            models = requests.get(f"{GROQ_URL}/models", headers=headers, timeout=30).json().get("data", [])
            names = ", ".join(sorted(m["id"] for m in models))
            raise SystemExit(f"model '{model}' not available. Set GROQ_MODEL in .env to one of: {names}")
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    raise SystemExit("Groq rate limit - try again in a minute")


def answer(question, hits, model):
    prompt = ask.ANSWER_PROMPT.format(question=question, passages=ask.format_passages(hits))
    return chat(prompt, model)


def dense_top(retriever, question):
    """Config A (dense only) top-K, for the answer-level comparison."""
    qv = retriever.embedder.encode([question], normalize_embeddings=True, convert_to_numpy=True)[0]
    return [retriever.chunks[i] for i in np.argsort(-(retriever.emb @ qv))[:ask.K]]


def evaluate(retriever, model):
    evalset = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    rows = []
    for n, item in enumerate(evalset, start=1):
        row = {"n": n, "question": item["question"], "gold": item["gold_chunk_id"]}
        for cfg, hits in (("A", dense_top(retriever, item["question"])), ("D", retriever.search(item["question"]))):
            text = answer(item["question"], hits, model)
            time.sleep(PAUSE_SECONDS)
            if REFUSAL in text:                       # the prompt's fixed "not in the passages" reply
                verdict = "NO_ANSWER"
            else:
                verdict = chat(JUDGE_PROMPT.format(gold=item["gold_text"], question=item["question"], answer=text), model)
                verdict = verdict.split()[0].strip(".,").upper() if verdict else "UNKNOWN"
                time.sleep(PAUSE_SECONDS)
            row[cfg] = {"answer": text, "verdict": verdict,
                        "gold_retrieved": any(h["chunk_id"] == item["gold_chunk_id"] for h in hits),
                        "years": [h["year"] for h in hits]}
        rows.append(row)
        print(f"  {n:>2}/16  A: {row['A']['verdict']:<10} D: {row['D']['verdict']}", flush=True)

    tally = {cfg: {v: sum(r[cfg]["verdict"] == v for r in rows) for v in ("CORRECT", "PARTIAL", "INCORRECT", "NO_ANSWER")}
             for cfg in ("A", "D")}
    OUT_FILE.parent.mkdir(exist_ok=True)
    OUT_FILE.write_text(json.dumps({"model": model, "judge": model, "tally": tally, "rows": rows},
                                   indent=1, ensure_ascii=False), encoding="utf-8")
    print("\nanswer verdicts (judged by the same model against the gold 2025 passage)")
    for cfg in ("A", "D"):
        print(f"  config {cfg}: " + "  ".join(f"{k} {v}" for k, v in tally[cfg].items()))
    print(f"saved {OUT_FILE}")


def main():
    load_env()
    model = os.getenv("GROQ_MODEL", DEFAULT_MODEL)
    retriever = ask.Retriever()
    print(f"answering with Groq model {model}\n")

    if sys.argv[1:2] == ["--eval"]:
        evaluate(retriever, model)
        return
    if len(sys.argv) > 1:
        q = " ".join(sys.argv[1:])
        hits = retriever.search(q)
        ask.show(q, hits, answer(q, hits, model))
        return
    print("Ask a question, or 'q' to quit.\n")
    while True:
        try:
            q = input("question > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() == "q":
            break
        hits = retriever.search(q)
        ask.show(q, hits, answer(q, hits, model))


if __name__ == "__main__":
    main()
