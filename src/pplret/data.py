"""Loading and saving corpus / QA files (JSON Lines)."""
from __future__ import annotations

import json
from pathlib import Path

from .config import PROCESSED, QA_DIR, SPLITS


def write_jsonl(rows, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_chunks(years=None) -> list[dict]:
    rows = read_jsonl(PROCESSED / "chunks.jsonl")
    return [r for r in rows if years is None or r["year"] in years]


def load_split_chunks(split: str) -> list[dict]:
    return load_chunks(SPLITS[split])


def load_qa(split: str) -> list[dict]:
    """QA rows: {qid, question, answer, source_chunk, type, relevant:[chunk ids]}"""
    return read_jsonl(QA_DIR / f"{split}.jsonl")


def qrels_from(qa: list[dict]) -> dict[str, set[str]]:
    return {q["qid"]: set(q["relevant"]) for q in qa}
