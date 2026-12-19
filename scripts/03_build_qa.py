"""Turn hand-written question drafts into a validated QA file with relevance labels.

Draft format (JSON list): [source_chunk_id, question, [answer spans], type]

Rules enforced here (so the labels are trustworthy):
  1. at least one answer span appears verbatim in the source chunk, and every
     alternate span appears somewhere in the same report;
  2. relevant chunks = every chunk of that report year containing any answer span
     (the same fact is often printed twice, e.g. unconsolidated and consolidated notes);
  3. spans that match more than MAX_MATCHES chunks are too generic and are rejected.

Usage: python scripts/03_build_qa.py data/qa/drafts/test_fy2025_draft.json test
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pplret.config import QA_DIR                 # noqa: E402
from pplret.data import load_chunks, write_jsonl  # noqa: E402

MAX_MATCHES = 6


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("’", "'")).strip().lower()


def main(draft_path: str, split: str):
    drafts = json.load(open(draft_path, encoding="utf-8"))
    year = int(drafts[0][0][:4])
    chunks = load_chunks([year])
    by_id = {c["chunk_id"]: c for c in chunks}
    normed = {c["chunk_id"]: norm(c["text"]) for c in chunks}
    rows, problems = [], []
    for i, (src, question, answers, qtype) in enumerate(drafts):
        if src not in by_id:
            problems.append(f"{src}: unknown chunk"); continue
        if not any(norm(a) in normed[src] for a in answers):
            problems.append(f"{src}: no answer span found in source chunk -> {answers}"); continue
        orphan = [a for a in answers if not any(norm(a) in t for t in normed.values())]
        if orphan:
            problems.append(f"{src}: alternate span found nowhere in the report -> {orphan}"); continue
        rel = sorted({cid for cid, t in normed.items() for a in answers if norm(a) in t})
        if len(rel) > MAX_MATCHES:
            problems.append(f"{src}: span too generic ({len(rel)} matches) -> {answers}"); continue
        rows.append({"qid": f"{split}_{year}_{i:03d}", "question": question, "answers": answers,
                     "source_chunk": src, "type": qtype, "year": year, "relevant": rel})
    write_jsonl(rows, QA_DIR / f"{split}.jsonl")
    multi = sum(len(r["relevant"]) > 1 for r in rows)
    print(f"{len(rows)} questions written to {QA_DIR / (split + '.jsonl')} "
          f"({multi} with more than one relevant chunk)")
    for p in problems:
        print("REJECTED", p)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
