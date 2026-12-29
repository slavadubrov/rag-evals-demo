"""Ranking metrics: Recall@k, Precision@k, Hit@k, nDCG@k, MRR, MAP and coverage.

A document is relevant or not; there are no grades. ``tests/test_retrieval_metrics.py`` checks the
example of the article: Recall@5 = 0.750, MRR = 0.625, nDCG@5 = 0.627.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from math import log2
from statistics import mean

from rag_evals.evaluation.latency import Tracer
from rag_evals.evaluation.statistics import bootstrap_mean
from rag_evals.types import RetrievalHit


def _unique(ranked: Sequence[str]) -> list[str]:
    """Keep the first place of each document. Two chunks of one document are one hit."""
    return list(dict.fromkeys(ranked))


def recall_at_k(ranked: Sequence[str], gold: Iterable[str], k: int) -> float:
    if k <= 0:
        return 0.0
    gold_set = set(gold)
    if not gold_set:
        return 0.0
    hits = sum(1 for d in _unique(ranked)[:k] if d in gold_set)
    return hits / len(gold_set)


def precision_at_k(ranked: Sequence[str], gold: Iterable[str], k: int) -> float:
    if k <= 0:
        return 0.0
    gold_set = set(gold)
    hits = sum(1 for d in _unique(ranked)[:k] if d in gold_set)
    return hits / k


def reciprocal_rank(ranked: Sequence[str], gold: Iterable[str]) -> float:
    gold_set = set(gold)
    for r, d in enumerate(_unique(ranked), start=1):
        if d in gold_set:
            return 1.0 / r
    return 0.0


def hit_rate_at_k(ranked: Sequence[str], gold: Iterable[str], k: int) -> float:
    if k <= 0:
        return 0.0
    gold_set = set(gold)
    return 1.0 if any(d in gold_set for d in _unique(ranked)[:k]) else 0.0


def ndcg_at_k(ranked: Sequence[str], gold: Iterable[str], k: int) -> float:
    """Binary relevance nDCG@k."""
    if k <= 0:
        return 0.0
    gold_set = set(gold)
    gains = [1.0 if d in gold_set else 0.0 for d in _unique(ranked)[:k]]
    dcg = sum(g / log2(i + 2) for i, g in enumerate(gains))
    n_gold_in_topk = min(k, len(gold_set))
    idcg = sum(1.0 / log2(i + 2) for i in range(n_gold_in_topk))
    return dcg / idcg if idcg else 0.0


def average_precision(ranked: Sequence[str], gold: Iterable[str]) -> float:
    gold_set = set(gold)
    if not gold_set:
        return 0.0
    hits = 0
    score = 0.0
    for r, d in enumerate(_unique(ranked), start=1):
        if d in gold_set:
            hits += 1
            score += hits / r
    return score / len(gold_set)


@dataclass
class RetrievalMetrics:
    recall_at_k: float
    precision_at_k: float
    mrr: float
    hit_rate_at_k: float
    ndcg_at_k: float
    map: float
    coverage: float
    k: int
    n_queries: int
    n_attempted: int = 0
    n_missing: int = 0
    n_scored: int = 0
    confidence_intervals: dict[str, tuple[float, float]] = field(default_factory=dict)


def evaluate_runs(
    runs: Mapping[str, Sequence[str]],
    gold: Mapping[str, Iterable[str]],
    *,
    k: int = 10,
) -> RetrievalMetrics:
    """Mean of each metric over all queries that have a relevant document.

    ``runs`` maps a query id to the found document ids, best first. ``gold`` maps it to the
    relevant ones. A query that is missing in ``runs`` scores zero.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    gold = {q: tuple(ids) for q, ids in gold.items()}
    qids = [q for q, ids in gold.items() if ids]
    missing = sum(q not in runs for q in qids)
    attempted = sum(q in runs for q in qids)
    runs = {q: runs.get(q, []) for q in qids}
    if not qids:
        raise ValueError("No queries with gold")
    recalls = [recall_at_k(runs[q], gold[q], k) for q in qids]
    precs = [precision_at_k(runs[q], gold[q], k) for q in qids]
    rrs = [reciprocal_rank(runs[q], gold[q]) for q in qids]
    hrs = [hit_rate_at_k(runs[q], gold[q], k) for q in qids]
    ndcgs = [ndcg_at_k(runs[q], gold[q], k) for q in qids]
    aps = [average_precision(runs[q], gold[q]) for q in qids]
    retrieved_universe = {d for q in qids for d in runs[q]}
    gold_universe = {d for q in qids for d in gold[q]}
    coverage = (
        len(retrieved_universe & gold_universe) / len(gold_universe) if gold_universe else 0.0
    )
    return RetrievalMetrics(
        recall_at_k=mean(recalls),
        precision_at_k=mean(precs),
        mrr=mean(rrs),
        hit_rate_at_k=mean(hrs),
        ndcg_at_k=mean(ndcgs),
        map=mean(aps),
        coverage=coverage,
        k=k,
        n_queries=len(qids),
        n_attempted=attempted,
        n_missing=missing,
        n_scored=len(qids),
        confidence_intervals={"recall_at_k": bootstrap_mean(recalls), "mrr": bootstrap_mean(rrs)},
    )


@dataclass
class SearchRun:
    runs: dict[str, list[str]] = field(default_factory=dict)
    errors: list[dict[str, str]] = field(default_factory=list)
    tracer: Tracer = field(default_factory=Tracer)


def run_queries(
    rows: Iterable[Mapping], retrieve: Callable[..., list[RetrievalHit]], *, limit: int
) -> SearchRun:
    """Search for every query. A query that raises an error has no run and is listed in errors."""
    out = SearchRun()
    for row in rows:
        try:
            with out.tracer.stage("retrieve"):
                hits = retrieve(row["query"], limit=limit)
        except Exception as exc:
            out.errors.append({"qid": row["qid"], "error_type": type(exc).__name__})
        else:
            out.runs[row["qid"]] = [h.doc_id for h in hits]
    return out
