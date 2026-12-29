"""How often does a metadata filter remove the right document before the search starts?

``rate_against_survivors`` counts the queries whose relevant documents were all removed.
``predicate_precision_recall`` compares filters that a model wrote with the right ones.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass


@dataclass
class FilterEvalRow:
    qid: str
    gold_excluded: bool
    reason: str  # 'gold-not-in-survivors' | 'gold-survives' | 'no-gold'


@dataclass
class FilterEvalResult:
    rate: float
    n_queries: int
    n_excluded: int
    rows: list[FilterEvalRow]


def _full_predicate(row: dict) -> dict:
    """The search filter plus the access filter, which the search must not change."""
    predicate = row.get("filter_predicate") or {}
    authorization = row.get("authorization_predicate") or {}
    if authorization and "eligible_gold_doc_ids" not in row:
        raise ValueError("Authorization requires explicit eligible gold")
    if set(predicate) & set(authorization):
        raise ValueError("Search predicates must not override authorization")
    return {**predicate, **authorization}


def rate_against_survivors(
    queries: Iterable[dict],
    survivors_for: Callable[[dict], set[str]],
) -> FilterEvalResult:
    """The false-exclusion rate over ``queries``.

    ``survivors_for`` returns the ids of all documents that pass a filter. With an index, this
    is ``QdrantStore.survivor_ids``. A document that the caller may not see is not a loss, so
    only ``eligible_gold_doc_ids`` count. A query without one is left out of the rate.
    """
    rows: list[FilterEvalRow] = []
    survivors: dict[str, set[str]] = {}
    for q in queries:
        predicate = _full_predicate(q)
        gold = set(q.get("eligible_gold_doc_ids", q.get("gold_doc_ids")) or [])
        if not gold:
            rows.append(FilterEvalRow(q["qid"], False, "no-gold"))
            continue
        key = json.dumps(predicate, sort_keys=True)
        if key not in survivors:
            survivors[key] = survivors_for(predicate)
        excluded = not gold & survivors[key]
        reason = "gold-not-in-survivors" if excluded else "gold-survives"
        rows.append(FilterEvalRow(q["qid"], excluded, reason))
    n_queries = sum(r.reason != "no-gold" for r in rows)
    n_excluded = sum(r.gold_excluded for r in rows)
    return FilterEvalResult(
        n_excluded / n_queries if n_queries else 0.0, n_queries, n_excluded, rows
    )


@dataclass
class PredicateClassifierMetrics:
    precision: float
    recall: float
    f1: float
    n: int


def predicate_precision_recall(
    predicted: list[dict[str, str]],
    gold: list[dict[str, str]],
) -> PredicateClassifierMetrics:
    """Compare predicted filters with the right ones.

    A filter is a dict {field: value}. Only an exact pair counts. The right field with a wrong
    value is one false positive and one false negative.
    """
    if len(predicted) != len(gold):
        raise ValueError("predicted and gold must align")
    tp = fp = fn = 0
    for p, g in zip(predicted, gold, strict=True):
        p_pairs = set(p.items())
        g_pairs = set(g.items())
        tp += len(p_pairs & g_pairs)
        fp += len(p_pairs - g_pairs)
        fn += len(g_pairs - p_pairs)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return PredicateClassifierMetrics(precision=precision, recall=recall, f1=f1, n=len(predicted))
