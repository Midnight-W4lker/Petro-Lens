"""Unit tests for the parts the results depend on: metrics, chunking, ICT, fusion."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest  # noqa: E402

from pplret.chunking import chunk_page            # noqa: E402
from pplret.ict import make_ict_pairs, sentences  # noqa: E402
from pplret.ingest import clean_text              # noqa: E402
from pplret.metrics import evaluate_run, ndcg_at_k, recall_at_k, reciprocal_rank  # noqa: E402
from pplret.retrievers import BM25Retriever, rrf_fuse, tokenize  # noqa: E402


def test_metrics_hand_computed():
    ranked = ["a", "b", "c", "d"]
    assert recall_at_k(ranked, {"c"}, 2) == 0.0
    assert recall_at_k(ranked, {"c"}, 3) == 1.0
    assert reciprocal_rank(ranked, {"b"}) == 0.5
    assert reciprocal_rank(ranked, {"z"}) == 0.0
    assert ndcg_at_k(["a"], {"a"}, 10) == pytest.approx(1.0)
    res = evaluate_run({"q1": ["x", "a"], "q2": ["b"]}, {"q1": {"a"}, "q2": {"b"}})
    assert res["MRR@10"] == pytest.approx((0.5 + 1.0) / 2)
    assert res["Recall@1"] == pytest.approx(0.5)


def test_chunking_overlap_and_ids():
    text = " ".join(f"w{i}" for i in range(450))
    ch = chunk_page(text, 2025, 7, size=200, overlap=40, min_words=40)
    assert [c.chunk_id for c in ch] == ["2025_p007_c00", "2025_p007_c01", "2025_p007_c02"]
    assert ch[0].text.split()[-40:] == ch[1].text.split()[:40]       # 40-word overlap
    covered = set(w for c in ch for w in c.text.split())
    assert covered == set(text.split())                              # no word lost


def test_short_page_dropped_and_bad_args():
    assert chunk_page("too short", 2025, 1) == []
    with pytest.raises(ValueError):
        chunk_page("a b c", 2025, 1, size=10, overlap=10)


def test_clean_text_removes_running_headers():
    raw = "Annual Report’2025 78 79 Profit rose.\n 196 197 Pakistan Petroleum Limited Next"
    out = clean_text(raw)
    assert "Annual Report" not in out and "Pakistan Petroleum Limited" not in out
    assert out.startswith("Profit rose.")


def test_ict_query_removed_from_positive():
    text = ("The Company drilled four development wells during the year in partner areas. "
            "Production averaged about 561 million standard cubic feet of gas per day overall. "
            "The Board approved participation in the onshore bid round for new exploration blocks.")
    pairs = make_ict_pairs([{"chunk_id": "c1", "text": text}], per_chunk=1, keep_prob=0.0, seed=1)
    assert len(pairs) == 1
    assert pairs[0]["query"] in sentences(text)
    assert pairs[0]["query"] not in pairs[0]["positive"]


def test_bm25_and_rrf():
    ids = ["d1", "d2", "d3"]
    docs = ["lease extension bonus paid", "collection ratio improved", "dividend declared per share"]
    bm = BM25Retriever(ids, docs)
    assert bm.search(["what was the lease extension bonus"], k=1)[0] == ["d1"]
    fused = rrf_fuse([[["d1", "d2"]], [["d2", "d1"]]])
    assert set(fused[0]) == {"d1", "d2"}
    assert "the" not in tokenize("the Company")
