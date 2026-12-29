"""Reciprocal rank fusion: the example of the article, and what the rule prefers."""

from __future__ import annotations

import pytest

from rag_evals.retrieval.hybrid_rrf import reciprocal_rank_fusion


def test_article_example_top3() -> None:
    dense = ["d3", "d7", "d1", "d4", "d2", "d9", "d10"]
    sparse = ["d2", "d3", "d8", "d1", "d11", "d4", "d6"]
    fused = reciprocal_rank_fusion([dense, sparse], k=60)
    top_ids = [doc for doc, _ in fused[:3]]
    assert top_ids == ["d3", "d2", "d1"]


def test_top1_score_matches_article() -> None:
    dense = ["d3", "d7", "d1", "d4", "d2", "d9", "d10"]
    sparse = ["d2", "d3", "d8", "d1", "d11", "d4", "d6"]
    fused = dict(reciprocal_rank_fusion([dense, sparse], k=60))
    # 1/(60+1) + 1/(60+2)
    assert fused["d3"] == pytest.approx(1 / 61 + 1 / 62, abs=1e-6)


def test_last_in_both_lists_beats_first_in_one() -> None:
    """With 50 results per list and k = 60, any document in both lists comes first."""
    dense = ["only dense", *(f"a{i}" for i in range(48)), "both"]
    sparse = [*(f"b{i}" for i in range(49)), "both"]
    fused = reciprocal_rank_fusion([dense, sparse])
    assert fused[0] == ("both", pytest.approx(2 / 110))
    assert fused[1] == ("only dense", pytest.approx(1 / 61))
