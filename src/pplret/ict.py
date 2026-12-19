"""Inverse Cloze Task (ICT) pseudo-queries for self-supervised retriever training.

Idea (Lee et al., 2019, "Latent Retrieval for Weakly Supervised Open Domain QA"):
take one sentence out of a passage and use it as a query whose positive is the
rest of the passage. This turns thousands of unlabelled report chunks into
training pairs without any manual labelling. The sentence is removed from the
positive so the model must learn meaning, not exact word overlap.
"""
from __future__ import annotations

import random
import re

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
_NUM = re.compile(r"^[\d,().%\-/]+$")


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text) if s.strip()]


def good_query_sentence(s: str) -> bool:
    w = s.split()
    if not 8 <= len(w) <= 40:
        return False
    n_num = sum(bool(_NUM.match(x)) for x in w)
    alpha_share = sum(c.isalpha() for c in s) / max(1, len(s))
    caps_share = sum(x.isupper() for x in w) / len(w)   # ALL-CAPS runs are headings / tables
    return (n_num <= 3 and alpha_share > 0.7 and caps_share < 0.3
            and w[0][:1].isalpha() and w[0][:1].isupper())


def make_ict_pairs(chunks: list[dict], per_chunk: int = 1, keep_prob: float = 0.1,
                   seed: int = 42) -> list[dict]:
    """Return {query, positive, chunk_id} rows. keep_prob: chance the sentence is
    left inside the positive (ICT paper uses 0.1 so the model also learns lexical match)."""
    rng = random.Random(seed)
    pairs = []
    for c in chunks:
        sents = sentences(c["text"])
        cands = [i for i, s in enumerate(sents) if good_query_sentence(s)]
        if len(sents) < 3 or not cands:
            continue
        for i in rng.sample(cands, min(per_chunk, len(cands))):
            rest = sents if rng.random() < keep_prob else sents[:i] + sents[i + 1:]
            pairs.append({"query": sents[i], "positive": " ".join(rest), "chunk_id": c["chunk_id"]})
    return pairs
