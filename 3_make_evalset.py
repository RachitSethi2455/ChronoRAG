"""
Step 3: Build the retrieval evaluation set.

  python 3_make_evalset.py            -> generate draft questions with Gemini
  python 3_make_evalset.py --review   -> hand-verify them (y/n/e), saves as you go

Reads   : chunks.json
Writes  : eval_set_draft.json  then  eval_set.json
"""

import json
import os
import random
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

CHUNKS_FILE = Path("chunks.json")
DRAFT_FILE = Path("eval_set_draft.json")
FINAL_FILE = Path("eval_set.json")

MODEL = "gemini-3.5-flash"
TARGET_YEAR = 2025          # questions are written against the CURRENT version
N_QUESTIONS = 30            # generate extra; some get skipped or rejected
MIN_CHUNK_WORDS = 90        # short chunks make vague questions
SLEEP_SECONDS = 12          # free-tier rate limiting (429s below ~12s)

PROMPT = """You are building a retrieval benchmark for Indian banking regulations.

Below is one passage from an RBI Master Circular.

Write ONE specific question that can be answered ONLY by this passage.

Rules:
- The question must be self-contained: no "this passage", "the above", "it".
- Name the subject explicitly (e.g. "urban co-operative banks", "housing loans").
- Prefer questions about concrete rules, limits, percentages, timelines or definitions.
- Do NOT quote the passage. Do NOT include the answer.
- If the passage is a table fragment, a heading, or too vague to support a
  specific question, reply with exactly: SKIP

Reply with the question text only, nothing else.

PASSAGE:
{text}
"""


# ----------------------------------------------------------------------
# generation
# ----------------------------------------------------------------------

def pick_chunks(chunks):
    """Stratified sample of current-year chunks, balanced across documents."""
    pool = [c for c in chunks
            if c["year"] == TARGET_YEAR and len(c["text"].split()) >= MIN_CHUNK_WORDS]
    by_doc = {}
    for c in pool:
        by_doc.setdefault(c["doc_slug"], []).append(c)

    rng = random.Random(42)
    per_doc = max(1, N_QUESTIONS // max(1, len(by_doc)))
    picked = []
    for slug, items in sorted(by_doc.items()):
        rng.shuffle(items)
        picked.extend(items[:per_doc])
        print(f"  {slug:<22} pool {len(items):>4}  picked {min(per_doc, len(items))}")
    rng.shuffle(picked)
    return picked[:N_QUESTIONS]


def generate():
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("GEMINI_API_KEY not found - check your .env file")

    from google import genai
    client = genai.Client(api_key=api_key)

    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    print(f"loaded {len(chunks)} chunks\n")

    # Re-runs are additive: keep earlier drafts, skip chunks already used.
    existing = json.loads(DRAFT_FILE.read_text(encoding="utf-8")) if DRAFT_FILE.exists() else []
    used = {d["gold_chunk_id"] for d in existing}
    if existing:
        print(f"resuming: {len(existing)} drafts already on file\n")

    picked = [c for c in pick_chunks(chunks) if c["chunk_id"] not in used]
    print(f"\ngenerating {len(picked)} new questions with {MODEL} ...\n")

    draft, skipped = list(existing), 0
    for i, chunk in enumerate(picked, start=1):
        prompt = PROMPT.format(text=chunk["text"])
        question = None
        for attempt in range(3):
            try:
                resp = client.models.generate_content(model=MODEL, contents=prompt)
                question = (resp.text or "").strip()
                break
            except Exception as exc:
                wait = 10 * (attempt + 1)
                print(f"  [{i}] error: {str(exc)[:70]} - retrying in {wait}s")
                time.sleep(wait)

        if not question or question.upper().startswith("SKIP"):
            skipped += 1
            print(f"  [{i:>2}/{len(picked)}] skipped")
        else:
            draft.append({
                "question": question,
                "gold_chunk_id": chunk["chunk_id"],
                "gold_section_key": f"{chunk['doc_slug']}||{chunk['section']}",
                "gold_doc": chunk["doc_title"],
                "gold_section": chunk["section"],
                "gold_text": chunk["text"],
            })
            print(f"  [{i:>2}/{len(picked)}] {question[:78]}")

        DRAFT_FILE.write_text(json.dumps(draft, indent=2, ensure_ascii=False), encoding="utf-8")
        time.sleep(SLEEP_SECONDS)

    DRAFT_FILE.write_text(json.dumps(draft, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\ngenerated {len(draft)} drafts ({skipped} skipped) -> {DRAFT_FILE}")
    print("\nNEXT:  python 3_make_evalset.py --review")


# ----------------------------------------------------------------------
# review
# ----------------------------------------------------------------------

def review():
    if not DRAFT_FILE.exists():
        raise SystemExit("no eval_set_draft.json - run without --review first")

    draft = json.loads(DRAFT_FILE.read_text(encoding="utf-8"))
    kept = json.loads(FINAL_FILE.read_text(encoding="utf-8")) if FINAL_FILE.exists() else []
    done = {k["question"] for k in kept}
    todo = [d for d in draft if d["question"] not in done]

    print(f"\n{len(kept)} already verified, {len(todo)} to go")
    print("y = keep    n = reject    e = edit question    q = save and quit\n")

    for i, item in enumerate(todo, start=1):
        print("=" * 72)
        print(f"[{i}/{len(todo)}]  {item['gold_doc']}  |  {item['gold_section'][:44]}")
        print("-" * 72)
        print("Q:", item["question"])
        print("-" * 72)
        print("PASSAGE:", item["gold_text"][:620])
        print("=" * 72)

        choice = input("keep? [y/n/e/q] ").strip().lower()
        if choice == "q":
            break
        if choice == "n":
            continue
        if choice == "e":
            new_q = input("new question: ").strip()
            if new_q:
                item["question"] = new_q
        kept.append(item)
        FINAL_FILE.write_text(json.dumps(kept, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nverified set: {len(kept)} questions -> {FINAL_FILE}")
    if len(kept) < 40:
        print("WARNING: under 40 verified questions - metrics get noisy below this.")


if __name__ == "__main__":
    review() if "--review" in sys.argv else generate()