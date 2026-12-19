"""Shared evaluation harness: run retrievers on a split, score them, save runs."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .data import load_qa, load_split_chunks, qrels_from
from .metrics import evaluate_run, per_query_rr


def corpus_for(split: str):
    chunks = load_split_chunks(split)
    return [c["chunk_id"] for c in chunks], [c["text"] for c in chunks], chunks


def score(name: str, ranked: list[list[str]], qa: list[dict]) -> dict:
    run = {q["qid"]: r for q, r in zip(qa, ranked)}
    res = evaluate_run(run, qrels_from(qa))
    return {"system": name, "n_queries": len(qa), **res}, run


def by_type(run: dict, qa: list[dict]) -> pd.DataFrame:
    rr = per_query_rr(run, qrels_from(qa))
    df = pd.DataFrame({"type": [q["type"] for q in qa], "rr": [rr[q["qid"]] for q in qa]})
    return df.groupby("type")["rr"].agg(["mean", "count"]).rename(columns={"mean": "MRR@10"})


def save_run(run: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump({q: r[:20] for q, r in run.items()}, open(path, "w"), indent=0)


def load_split(split: str):
    return load_qa(split)
