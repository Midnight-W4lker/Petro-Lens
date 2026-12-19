"""Retrieval metrics. Each query can have several relevant chunks (the same fact is
often printed in both the Directors' report and the financial statements)."""
from __future__ import annotations

import math
from typing import Iterable, Sequence


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """1 if any relevant chunk is in the top k (hit rate), else 0."""
    return float(any(c in relevant for c in ranked[:k]))


def reciprocal_rank(ranked: Sequence[str], relevant: set[str], k: int = 10) -> float:
    for i, c in enumerate(ranked[:k]):
        if c in relevant:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int = 10) -> float:
    dcg = sum(1.0 / math.log2(i + 2) for i, c in enumerate(ranked[:k]) if c in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal else 0.0


def evaluate_run(run: dict[str, list[str]], qrels: dict[str, set[str]],
                 ks: Iterable[int] = (1, 5, 10)) -> dict[str, float]:
    """run: query_id -> ranked chunk ids; qrels: query_id -> relevant chunk ids."""
    ks = list(ks)
    out = {f"Recall@{k}": 0.0 for k in ks}
    out["MRR@10"] = 0.0
    out["nDCG@10"] = 0.0
    n = 0
    for qid, rel in qrels.items():
        ranked = run.get(qid, [])
        for k in ks:
            out[f"Recall@{k}"] += recall_at_k(ranked, rel, k)
        out["MRR@10"] += reciprocal_rank(ranked, rel, 10)
        out["nDCG@10"] += ndcg_at_k(ranked, rel, 10)
        n += 1
    return {m: v / n for m, v in out.items()} if n else out


def per_query_rr(run, qrels, k: int = 10) -> dict[str, float]:
    return {q: reciprocal_rank(run.get(q, []), rel, k) for q, rel in qrels.items()}
