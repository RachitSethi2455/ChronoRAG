"""
Step 1: Parse RBI Master Circular PDFs into metadata-rich chunks.

Reads   : data/pdfs/*.pdf   (named YYYY_topic_name.pdf)
Writes  : chunks.json
"""

import json
import re
from pathlib import Path

import pymupdf

PDF_DIR = Path("data/pdfs")
OUT_FILE = Path("chunks.json")

TARGET_WORDS = 350      # rough chunk size
OVERLAP_WORDS = 50      # carry-over between chunks
MIN_WORDS = 40          # discard chunks smaller than this
MAX_NUMERIC_RATIO = 0.40  # drop flattened table rows

# Excluded: ~290-page Basel III annex, 57% of the corpus and mostly tables.
EXCLUDE_SLUGS = {"capital_regulations", "lead_bank_scheme"}
# Matches "1.", "2.1", "4.2.1 Something"
HEADING_RE = re.compile(r"^\s*(\d+(?:\.\d+)*)\.?\s+(\S.{0,90})$")


def parse_filename(path: Path):
    """2025_housing_finance.pdf -> (2025, 'housing_finance', 'Housing Finance')"""
    stem = path.stem
    year_str, _, slug = stem.partition("_")
    if not year_str.isdigit() or not slug:
        return None
    title = slug.replace("_", " ").replace("-", " ").title()
    return int(year_str), slug, title


def looks_like_heading(line: str) -> bool:
    line = line.strip()
    if not line or len(line) > 80 or len(line.split()) > 12:
        return False

    match = HEADING_RE.match(line)
    if match:
        rest = match.group(2).strip()
        # "30 per cent of the total assets" is body text, not a heading:
        # a real heading's first word after the number is capitalised,
        # and a heading does not run on into another sentence.
        if rest[:1].isupper() and ". " not in rest:
            return True

    # ALL CAPS headings, e.g. "ANNEX I"
    letters = [c for c in line if c.isalpha()]
    return bool(letters) and all(c.isupper() for c in letters) and len(line.split()) <= 8


def extract_lines(pdf_path: Path):
    """Yield (page_number, line_text) for every non-empty line."""
    doc = pymupdf.open(pdf_path)
    for page_no, page in enumerate(doc, start=1):
        for raw in page.get_text().splitlines():
            line = raw.strip()
            if line:
                yield page_no, line
    doc.close()


def flush(buffer, meta, section, page, counter):
    """Turn a word buffer into one chunk dict."""
    text = " ".join(buffer).strip()
    tokens = text.split()
    if len(tokens) < MIN_WORDS:
        return None
    numeric = sum(any(ch.isdigit() for ch in t) for t in tokens) / len(tokens)
    if numeric > MAX_NUMERIC_RATIO:
        return None   # flattened table rows: unretrievable noise
    year, slug, title = meta
    embed_text = f"{title} > {section} > {text}" if section else f"{title} > {text}"
    return {
        "chunk_id": f"{year}_{slug}_{counter:04d}",
        "source_file": f"{year}_{slug}.pdf",
        "year": year,
        "doc_slug": slug,
        "doc_title": title,
        "section": section or "(preamble)",
        "page": page,
        "text": text,
        "embed_text": embed_text,
    }


def chunk_pdf(pdf_path: Path):
    meta = parse_filename(pdf_path)
    if meta is None:
        print(f"  !! skipping {pdf_path.name} - expected YYYY_name.pdf")
        return []
    if meta[1] in EXCLUDE_SLUGS:
        print(f"  -- excluded {pdf_path.name} (see EXCLUDE_SLUGS)")
        return []

    chunks = []
    buffer, section, start_page, counter = [], "", 1, 0

    for page_no, line in extract_lines(pdf_path):
        if looks_like_heading(line):
            # Only break here if we have enough material; otherwise let the
            # short section merge forward so no content is lost.
            if len(buffer) >= MIN_WORDS:
                chunk = flush(buffer, meta, section, start_page, counter)
                if chunk:
                    chunks.append(chunk)
                    counter += 1
                buffer, start_page = [], page_no
            section = line
            continue

        buffer.extend(line.split())

        if len(buffer) >= TARGET_WORDS:
            chunk = flush(buffer, meta, section, start_page, counter)
            if chunk:
                chunks.append(chunk)
                counter += 1
            buffer = buffer[-OVERLAP_WORDS:]
            start_page = page_no

    chunk = flush(buffer, meta, section, start_page, counter)
    if chunk:
        chunks.append(chunk)

    return chunks


def main():
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {PDF_DIR.resolve()}")
        return

    all_chunks = []
    for pdf in pdfs:
        made = chunk_pdf(pdf)
        all_chunks.extend(made)
        print(f"  {pdf.name:<38} {len(made):>4} chunks")

    OUT_FILE.write_text(json.dumps(all_chunks, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- summary ---
    years = sorted({c["year"] for c in all_chunks})
    slugs = sorted({c["doc_slug"] for c in all_chunks})
    pairs = [s for s in slugs if len({c["year"] for c in all_chunks if c["doc_slug"] == s}) > 1]
    words = [len(c["text"].split()) for c in all_chunks]

    print("\n" + "=" * 55)
    print(f"total chunks     : {len(all_chunks)}")
    print(f"years            : {years}")
    print(f"documents        : {len(slugs)}")
    print(f"versioned topics : {len(pairs)}  -> {pairs}")
    print(f"words per chunk  : min {min(words)}  avg {sum(words)//len(words)}  max {max(words)}")
    print(f"saved to         : {OUT_FILE.resolve()}")
    print("=" * 55)

    print("\nSample chunk:")
    sample = all_chunks[len(all_chunks) // 2]
    for key in ("chunk_id", "year", "doc_title", "section", "page"):
        print(f"  {key:<11}: {sample[key]}")
    print(f"  text       : {sample['text'][:160]}...")


if __name__ == "__main__":
    main()