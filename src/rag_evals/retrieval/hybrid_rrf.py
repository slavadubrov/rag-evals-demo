"""Merge dense and BM25 search with reciprocal rank fusion (Cormack et al., SIGIR 2009).

    score(d) = sum over the lists of 1 / (k + place of d in the list)

Only the places count, because the scores of the two searches have different scales. With k = 60
and 50 results per list, a document in both lists always comes before a document in only one.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from rag_evals.types import RetrievalHit

DEFAULT_K = 60  # the value from the paper


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], *, k: int = DEFAULT_K
) -> list[tuple[str, float]]:
    """Merge lists of document ids. Returns (doc_id, score) pairs, best first."""
    if k < 0:
        raise ValueError("RRF k must be nonnegative")
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc in enumerate(dict.fromkeys(ranking), start=1):
            scores[doc] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


def fuse_hits(
    rankings: Sequence[Sequence[RetrievalHit]],
    *,
    k: int = DEFAULT_K,
    limit: int | None = None,
) -> list[RetrievalHit]:
    """Merge search results by document. A document keeps its best chunk of the first list that has it."""
    if k < 0 or (limit is not None and limit < 0):
        raise ValueError("k and limit must be nonnegative")
    rrf_scores: dict[str, float] = defaultdict(float)
    representative: dict[str, RetrievalHit] = {}
    for ranking in rankings:
        unique = {h.doc_id: h for h in reversed(ranking)}
        ordered = [unique[d] for d in dict.fromkeys(h.doc_id for h in ranking)]
        for rank, hit in enumerate(ordered, start=1):
            rrf_scores[hit.doc_id] += 1.0 / (k + rank)
            representative.setdefault(hit.doc_id, hit)
    fused = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)
    if limit is not None:
        fused = fused[:limit]
    return [
        RetrievalHit(
            doc_id=doc_id,
            score=score,
            chunk_id=representative[doc_id].chunk_id,
            text=representative[doc_id].text,
            metadata=representative[doc_id].metadata,
        )
        for doc_id, score in fused
    ]


class HybridRetriever:
    """Run both searches with ``per_lane`` results each and merge them."""

    def __init__(self, dense, sparse, *, k: int = DEFAULT_K) -> None:
        self.dense = dense
        self.sparse = sparse
        self.k = k

    def __call__(
        self,
        query: str,
        *,
        limit: int = 10,
        per_lane: int = 50,
        predicates: dict[str, object] | None = None,
    ) -> list[RetrievalHit]:
        dense_hits = self.dense(query, limit=per_lane, predicates=predicates)
        sparse_hits = self.sparse(query, limit=per_lane, predicates=predicates)
        return fuse_hits([dense_hits, sparse_hits], k=self.k, limit=limit)
