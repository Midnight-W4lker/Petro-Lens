"""Evaluate the non-neural baselines (and optionally dense / reranked systems).

Usage:
  python scripts/04_run_baselines.py                       # BM25, TF-IDF, RRF on val + test
  python scripts/04_run_baselines.py --dense BAAI/bge-base-en-v1.5
  python scripts/04_run_baselines.py --dense models/bge-ppl --rerank models/reranker-ppl
Writes results/baselines_<split>.csv and results/runs/<split>_<system>.json
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pplret.config import RESULTS                                   # noqa: E402
from pplret.evaluate import by_type, corpus_for, load_split, save_run, score  # noqa: E402
from pplret.retrievers import (BM25Retriever, CrossEncoderReranker,  # noqa: E402
                               DenseRetriever, TfidfRetriever, rrf_fuse)


def slug(s):
    return "".join(ch if ch.isalnum() else "_" for ch in s).strip("_").lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--dense", nargs="*", default=[], help="HF model names or local folders")
    ap.add_argument("--rerank", default=None, help="cross-encoder used to rerank a first-stage run")
    ap.add_argument("--rerank-base", default="BM25", help="which system's ranking to rerank (default BM25)")
    ap.add_argument("--top-n", type=int, default=20, help="how many first-stage results the reranker sees")
    ap.add_argument("--pooling", default="cls", choices=["cls", "mean"])
    ap.add_argument("--prefix", default=None, help="query prefix for dense models (default: bge prefix)")
    ap.add_argument("--tag", default="baselines")
    args = ap.parse_args()

    for split in args.splits:
        qa = load_split(split)
        ids, texts, chunks = corpus_for(split)
        queries = [q["question"] for q in qa]
        systems = {}
        bm25 = BM25Retriever(ids, texts).search(queries)
        systems["BM25"] = bm25
        systems["TF-IDF (1-2 gram)"] = TfidfRetriever(ids, texts).search(queries)
        systems["RRF(BM25 + TF-IDF)"] = rrf_fuse([bm25, systems["TF-IDF (1-2 gram)"]])
        for m in args.dense:
            kw = {"pooling": args.pooling}
            if args.prefix is not None:
                kw["query_prefix"] = args.prefix
            d = DenseRetriever(m, ids, texts, **kw)
            systems[d.name] = d.search(queries)
            systems[f"RRF(BM25 + {d.name})"] = rrf_fuse([bm25, systems[d.name]])
        if args.rerank:
            first = args.rerank_base if args.rerank_base in systems else "BM25"
            rr = CrossEncoderReranker(args.rerank, dict(zip(ids, texts)))
            systems[f"{first} -> {rr.name}"] = rr.rerank(queries, systems[first], top_n=args.top_n)

        rows = []
        for name, ranked in systems.items():
            row, run = score(name, ranked, qa)
            rows.append(row)
            save_run(run, RESULTS / "runs" / f"{split}_{slug(name)}.json")
            if name == "BM25":
                by_type(run, qa).round(3).to_csv(RESULTS / f"bm25_by_type_{split}.csv")
        df = pd.DataFrame(rows).round(4)
        df.to_csv(RESULTS / f"{args.tag}_{split}.csv", index=False)
        print(f"\n=== {split.upper()} (FY{qa[0]['year']}, {len(qa)} questions, {len(ids)} chunks) ===")
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
