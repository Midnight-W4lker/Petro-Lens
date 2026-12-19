"""Live demo: ask PetroLens a question and see the top passages with their report page.

Usage:
  python scripts/search.py "What was PPL's collection ratio in FY 2025?"
  python scripts/search.py --year 2024 "How much did PPL spend on CSR?"
  python scripts/search.py            # interactive: type questions, empty line to quit
Uses BM25 (the current module). After Milestone 3, --dense <model folder> adds the fine-tuned model.
"""
import argparse
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pplret.data import load_chunks                  # noqa: E402
from pplret.retrievers import BM25Retriever, DenseRetriever, rrf_fuse  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--year", type=int, default=2025, choices=[2022, 2023, 2024, 2025])
    ap.add_argument("-k", type=int, default=3)
    ap.add_argument("--dense", default=None, help="optional fine-tuned bi-encoder folder")
    args = ap.parse_args()

    chunks = load_chunks([args.year])
    ids, texts = [c["chunk_id"] for c in chunks], [c["text"] for c in chunks]
    by_id = {c["chunk_id"]: c for c in chunks}
    bm25 = BM25Retriever(ids, texts)
    dense = DenseRetriever(args.dense, ids, texts) if args.dense else None
    print(f"PetroLens · searching {len(chunks)} passages of the FY{args.year} annual report"
          + (" (BM25 + fine-tuned dense)" if dense else " (BM25)"))

    def answer(q):
        ranked = bm25.search([q], k=50)
        if dense:
            ranked = rrf_fuse([ranked, dense.search([q], k=50)])
        for rank, cid in enumerate(ranked[0][:args.k], 1):
            c = by_id[cid]
            print(f"\n[{rank}] FY{c['year']} report, PDF page {c['page']}  ({cid})")
            print(textwrap.indent(textwrap.fill(c["text"][:420] + " ...", 100), "    "))

    if args.question:
        answer(" ".join(args.question))
        return
    while True:
        q = input("\nQuestion> ").strip()
        if not q:
            break
        answer(q)


if __name__ == "__main__":
    main()
