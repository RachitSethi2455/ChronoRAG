"""
Step 3 (no-API version): hand-author the retrieval evaluation set.

  python 3b_write_evalset.py

Shows one passage at a time. You type a question it answers.
Saves after every entry, so quitting never loses work.
Output schema matches 3_make_evalset.py, so step 4 works unchanged.
"""

import json
import random
from pathlib import Path

CHUNKS_FILE = Path("chunks.json")
FINAL_FILE = Path("eval_set.json")

TARGET_YEAR = 2025
TARGET_COUNT = 30
MIN_CHUNK_WORDS = 90
SHOW_CHARS = 900


def pick_chunks(chunks, already_used):
    """Stratified pool of current-year chunks, balanced across documents."""
    pool = [c for c in chunks
            if c["year"] == TARGET_YEAR
            and len(c["text"].split()) >= MIN_CHUNK_WORDS
            and c["chunk_id"] not in already_used]

    by_doc = {}
    for c in pool:
        by_doc.setdefault(c["doc_slug"], []).append(c)

    rng = random.Random(7)
    ordered = []
    for items in by_doc.values():
        rng.shuffle(items)

    # round-robin across documents so every doc gets covered early
    while any(by_doc.values()):
        for slug in sorted(by_doc):
            if by_doc[slug]:
                ordered.append(by_doc[slug].pop())
    return ordered


def main():
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    kept = json.loads(FINAL_FILE.read_text(encoding="utf-8")) if FINAL_FILE.exists() else []
    used = {k["gold_chunk_id"] for k in kept}

    queue = pick_chunks(chunks, used)

    print("=" * 74)
    print("  Read the passage. Type a question that it answers.")
    print("  Enter (blank) = skip this passage      q = save and quit")
    print(f"  Already written: {len(kept)}    target: {TARGET_COUNT}")
    print("=" * 74)

    for chunk in queue:
        if len(kept) >= TARGET_COUNT:
            print(f"\nReached {TARGET_COUNT}. Run again if you want more.")
            break

        print("\n" + "=" * 74)
        print(f"[{len(kept) + 1}/{TARGET_COUNT}]  {chunk['doc_title']}  |  {chunk['section'][:46]}")
        print("-" * 74)
        text = chunk["text"]
        print(text[:SHOW_CHARS] + ("..." if len(text) > SHOW_CHARS else ""))
        print("=" * 74)

        answer = input("question > ").strip()

        if answer.lower() == "q":
            break
        if not answer:
            continue
        if len(answer.split()) < 4:
            print("  too short - skipping (make it a full question)")
            continue

        kept.append({
            "question": answer,
            "gold_chunk_id": chunk["chunk_id"],
            "gold_section_key": f"{chunk['doc_slug']}||{chunk['section']}",
            "gold_doc": chunk["doc_title"],
            "gold_section": chunk["section"],
            "gold_text": chunk["text"],
        })
        FINAL_FILE.write_text(json.dumps(kept, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- summary ----
    print("\n" + "=" * 74)
    print(f"eval set: {len(kept)} questions -> {FINAL_FILE}")
    by_doc = {}
    for k in kept:
        by_doc[k["gold_doc"]] = by_doc.get(k["gold_doc"], 0) + 1
    for doc, n in sorted(by_doc.items()):
        print(f"  {doc:<24} {n}")
    if len(kept) < 25:
        print("\nUnder 25 questions - metrics will be very noisy. Run again to top up.")
    print("=" * 74)


if __name__ == "__main__":
    main()