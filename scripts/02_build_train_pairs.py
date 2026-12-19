"""Build self-supervised training pairs from the TRAIN years only (FY2022-FY2023).

Output: data/processed/train_pairs.jsonl with
  {query, positive, chunk_id, hard_negatives: [chunk texts]}
Pairs whose query or passage contains a validation/test answer span are dropped,
so no evaluation fact is ever seen in training, even as repeated boilerplate.
Hard negatives = high-scoring BM25 chunks from the same year that are NOT the
positive: passages that look similar but are wrong. They teach the model the
fine distinctions a reranker needs.

Usage: python scripts/02_build_train_pairs.py [--per-chunk 2] [--negatives 3]
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pplret.config import PROCESSED, SEED, SPLITS     # noqa: E402
from pplret.data import load_chunks, load_qa, write_jsonl  # noqa: E402
from pplret.ict import make_ict_pairs                 # noqa: E402
from pplret.retrievers import BM25Retriever           # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-chunk", type=int, default=2)
    ap.add_argument("--negatives", type=int, default=3)
    args = ap.parse_args()

    rng = random.Random(SEED)
    rows = []
    for year in SPLITS["train"]:
        chunks = [c for c in load_chunks([year]) if c["numeric_ratio"] < 0.5]
        pairs = make_ict_pairs(chunks, per_chunk=args.per_chunk, seed=SEED + year)
        bm25 = BM25Retriever([c["chunk_id"] for c in chunks], [c["text"] for c in chunks])
        id2text = {c["chunk_id"]: c["text"] for c in chunks}
        ranked = bm25.search([p["query"] for p in pairs], k=30)
        for p, cand in zip(pairs, ranked):
            # skip the top few (often near-duplicates of the positive), then sample
            pool = [c for c in cand[3:] if c != p["chunk_id"]]
            negs = rng.sample(pool, min(args.negatives, len(pool)))
            p["hard_negatives"] = [id2text[c] for c in negs]
            p["year"] = year
        rows += pairs
        print(f"FY{year}: {len(pairs)} ICT pairs from {len(chunks)} chunks")
    # Strict de-duplication: annual reports repeat boilerplate every year, so an old-year
    # training pair can contain the exact sentence a val/test question is about. Drop it.
    spans = [a.lower() for split in ("val", "test") for q in load_qa(split) for a in q["answers"]]
    before = len(rows)
    rows = [r for r in rows
            if not any(sp in r["query"].lower() or sp in r["positive"].lower() for sp in spans)]
    print(f"removed {before - len(rows)} pairs that contain a val/test answer span (boilerplate overlap)")
    rng.shuffle(rows)
    write_jsonl(rows, PROCESSED / "train_pairs.jsonl")
    print(f"{len(rows)} training pairs -> {PROCESSED / 'train_pairs.jsonl'}")
    print("example query:", rows[0]["query"])


if __name__ == "__main__":
    main()
