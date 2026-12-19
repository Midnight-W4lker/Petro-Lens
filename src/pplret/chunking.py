"""Step 2: page text -> overlapping word-window chunks with metadata.

Chunks never cross a page boundary, so every chunk cites exactly one page.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict

from .config import CHUNK_WORDS, CHUNK_OVERLAP, MIN_CHUNK_WORDS

_NUMERIC = re.compile(r"^[\d,().%\-/]+$")


@dataclass
class Chunk:
    chunk_id: str
    year: int
    page: int
    text: str
    n_words: int
    numeric_ratio: float  # share of tokens that are numbers; high = a table

    def to_dict(self) -> dict:
        return asdict(self)


def numeric_ratio(words: list[str]) -> float:
    if not words:
        return 0.0
    return sum(bool(_NUMERIC.match(w)) for w in words) / len(words)


def chunk_page(text: str, year: int, page: int,
               size: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP,
               min_words: int = MIN_CHUNK_WORDS) -> list[Chunk]:
    if size <= overlap:
        raise ValueError("chunk size must be larger than the overlap")
    words = text.split()
    chunks: list[Chunk] = []
    step = size - overlap
    start = 0
    idx = 0
    while start < len(words):
        window = words[start:start + size]
        # A short tail is merged into the previous chunk instead of standing alone.
        if len(window) < min_words and chunks:
            prev = chunks[-1]
            extra = words[start + overlap:] if start + overlap < len(words) else []
            if extra:
                merged = prev.text.split() + extra
                chunks[-1] = Chunk(prev.chunk_id, year, page, " ".join(merged),
                                   len(merged), numeric_ratio(merged))
            break
        if len(window) >= min_words:
            chunks.append(Chunk(f"{year}_p{page:03d}_c{idx:02d}", year, page,
                                " ".join(window), len(window), numeric_ratio(window)))
            idx += 1
        if start + size >= len(words):
            break
        start += step
    return chunks
