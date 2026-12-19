"""Step 1 of the pipeline: PDF -> clean page text.

Each PDF page in these reports is a two-page spread, so one PDF page can hold
two printed page numbers. We keep the PDF page index as the citation key.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict

import pymupdf

# Running header printed on every spread, e.g. "Annual Report'2025 78 79"
_HEADER = re.compile(r"Annual Report\s*[’'`]?\s*20\d\d(\s+\d{1,3}){0,2}", re.IGNORECASE)
# Running header used in FY2023/FY2024 spreads, e.g. "196 197 Pakistan Petroleum Limited"
_HEADER2 = re.compile(r"\b\d{1,3}\s+\d{1,3}\s+Pakistan Petroleum Limited\b")
_WS = re.compile(r"\s+")
_HYPHEN_BREAK = re.compile(r"(\w)-\s*\n\s*(\w)")


@dataclass
class Page:
    year: int
    page: int  # 1-based PDF page index
    text: str
    n_words: int

    def to_dict(self) -> dict:
        return asdict(self)


def clean_text(raw: str) -> str:
    """Normalise one page of extracted text."""
    t = _HYPHEN_BREAK.sub(r"\1\2", raw)          # re-join words split across lines
    t = t.replace(" ", " ").replace("’", "'").replace("‘", "'")
    t = t.replace("“", '"').replace("”", '"').replace("–", "-").replace("—", "-")
    t = t.replace("•", " ")                  # bullet glyphs
    t = _HEADER.sub(" ", t)
    t = _HEADER2.sub(" ", t)
    t = _WS.sub(" ", t).strip()
    return t


def extract_pages(pdf_path, year: int) -> list[Page]:
    doc = pymupdf.open(pdf_path)
    pages = []
    for i, p in enumerate(doc):
        text = clean_text(p.get_text())
        pages.append(Page(year=year, page=i + 1, text=text, n_words=len(text.split())))
    return pages
