"""Retrievers: sparse (BM25, TF-IDF), dense (bi-encoder), fusion (RRF) and reranking.

All retrievers share one interface: search(queries, k) -> list of ranked chunk-id lists.
The dense and reranker classes import torch/transformers lazily, so the sparse
baselines run on any laptop.
"""
from __future__ import annotations

import re
from typing import Sequence

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
STOPWORDS = set("""a an the of and or to in on for by with at from as is are was were be been
being this that these those it its into than then which who whom what when where why how
our your their his her we you they he she i me my us them do does did has have had not no
during year years company""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25Retriever:
    name = "BM25"

    def __init__(self, ids: Sequence[str], texts: Sequence[str], k1: float = 1.5, b: float = 0.75):
        from rank_bm25 import BM25Okapi
        self.ids = list(ids)
        self.bm25 = BM25Okapi([tokenize(t) for t in texts], k1=k1, b=b)

    def scores(self, query: str) -> np.ndarray:
        return self.bm25.get_scores(tokenize(query))

    def search(self, queries: Sequence[str], k: int = 100) -> list[list[str]]:
        out = []
        for q in queries:
            s = self.scores(q)
            top = np.argsort(-s)[:k]
            out.append([self.ids[i] for i in top])
        return out


class TfidfRetriever:
    name = "TF-IDF"

    def __init__(self, ids: Sequence[str], texts: Sequence[str]):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.ids = list(ids)
        self.vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                                   ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        self.mat = self.vec.fit_transform(texts)

    def search(self, queries: Sequence[str], k: int = 100) -> list[list[str]]:
        q = self.vec.transform(queries)
        sims = (q @ self.mat.T).toarray()
        return [[self.ids[i] for i in np.argsort(-row)[:k]] for row in sims]


def rrf_fuse(runs: Sequence[list[list[str]]], k: int = 100, c: int = 60) -> list[list[str]]:
    """Reciprocal rank fusion: score(d) = sum over runs of 1 / (c + rank(d))."""
    fused = []
    for per_query in zip(*runs):
        score: dict[str, float] = {}
        for ranked in per_query:
            for r, d in enumerate(ranked):
                score[d] = score.get(d, 0.0) + 1.0 / (c + r + 1)
        fused.append([d for d, _ in sorted(score.items(), key=lambda x: -x[1])[:k]])
    return fused


class DenseRetriever:
    """Bi-encoder: embed query and passages separately, rank by cosine similarity.

    Works with any Hugging Face encoder (e.g. BAAI/bge-base-en-v1.5) or a local
    fine-tuned checkpoint folder. Uses CLS pooling + L2 normalisation, as bge does.
    """

    def __init__(self, model_name_or_path: str, ids: Sequence[str], texts: Sequence[str],
                 query_prefix: str = "Represent this sentence for searching relevant passages: ",
                 batch_size: int = 64, max_len: int = 384, device: str | None = None,
                 pooling: str = "cls"):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModel.from_pretrained(model_name_or_path).to(self.device).eval()
        self.ids, self.query_prefix = list(ids), query_prefix
        self.batch_size, self.max_len, self.pooling = batch_size, max_len, pooling
        self.name = f"Dense({model_name_or_path.split('/')[-1]})"
        self.doc_emb = self.encode(list(texts))

    def encode(self, texts: list[str]) -> np.ndarray:
        torch = self.torch
        outs = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                batch = self.tok(texts[i:i + self.batch_size], padding=True, truncation=True,
                                 max_length=self.max_len, return_tensors="pt").to(self.device)
                h = self.model(**batch).last_hidden_state
                emb = pool(h, batch["attention_mask"], self.pooling)
                outs.append(torch.nn.functional.normalize(emb, dim=-1).cpu().numpy())
        return np.vstack(outs)

    def search(self, queries: Sequence[str], k: int = 100) -> list[list[str]]:
        q = self.encode([self.query_prefix + x for x in queries])
        sims = q @ self.doc_emb.T
        return [[self.ids[i] for i in np.argsort(-row)[:k]] for row in sims]


def pool(hidden, mask, how: str = "cls"):
    if how == "cls":
        return hidden[:, 0]
    m = mask.unsqueeze(-1).float()
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)


class CrossEncoderReranker:
    """Scores (query, passage) pairs jointly; reorders the top-n of a first-stage run."""

    def __init__(self, model_name_or_path: str, id2text: dict[str, str], batch_size: int = 32,
                 max_len: int = 384, device: str | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path).to(self.device).eval()
        self.id2text, self.batch_size, self.max_len = id2text, batch_size, max_len
        self.name = f"Rerank({model_name_or_path.split('/')[-1]})"

    def score(self, query: str, cand: list[str]) -> np.ndarray:
        torch = self.torch
        scores = []
        with torch.no_grad():
            for i in range(0, len(cand), self.batch_size):
                ids = cand[i:i + self.batch_size]
                b = self.tok([query] * len(ids), [self.id2text[c] for c in ids], padding=True,
                             truncation=True, max_length=self.max_len, return_tensors="pt").to(self.device)
                logits = self.model(**b).logits
                scores.append(logits[:, 0].float().cpu().numpy() if logits.shape[-1] == 1
                              else logits.softmax(-1)[:, 1].float().cpu().numpy())
        return np.concatenate(scores) if scores else np.array([])

    def rerank(self, queries: Sequence[str], first_stage: list[list[str]], top_n: int = 50) -> list[list[str]]:
        out = []
        for q, ranked in zip(queries, first_stage):
            head, tail = ranked[:top_n], ranked[top_n:]
            s = self.score(q, head)
            out.append([head[i] for i in np.argsort(-s)] + tail)
        return out
