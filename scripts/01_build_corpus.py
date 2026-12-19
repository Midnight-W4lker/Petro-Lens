"""PDF reports -> data/processed/pages.jsonl and chunks.jsonl.

Usage:  python scripts/01_build_corpus.py
Needs:  data/raw/PPL_AR_2022.pdf ... PPL_AR_2025.pdf  (see README for sources)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pplret.chunking import chunk_page          # noqa: E402
from pplret.config import PROCESSED, YEARS, raw_pdf  # noqa: E402
from pplret.data import write_jsonl              # noqa: E402
from pplret.ingest import extract_pages          # noqa: E402


def main():
    all_pages, all_chunks = [], []
    for y in YEARS:
        pdf = raw_pdf(y)
        if not pdf.exists():
            sys.exit(f"Missing {pdf}. Download the report (see README) and retry.")
        pages = extract_pages(pdf, y)
        chunks = [c for p in pages for c in chunk_page(p.text, y, p.page)]
        all_pages += [p.to_dict() for p in pages]
        all_chunks += [c.to_dict() for c in chunks]
        print(f"FY{y}: {len(pages)} PDF pages -> {len(chunks)} chunks")
    write_jsonl(all_pages, PROCESSED / "pages.jsonl")
    write_jsonl(all_chunks, PROCESSED / "chunks.jsonl")
    print(f"Total: {len(all_chunks)} chunks written to {PROCESSED / 'chunks.jsonl'}")


if __name__ == "__main__":
    main()
