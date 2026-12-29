"""The example of the article: two of four queries lose their document to the filter."""

from __future__ import annotations

import pytest

from rag_evals.evaluation.filter_exclusion import (
    predicate_precision_recall,
    rate_against_survivors,
)

DOCS = {  # id: (tenant, locale)
    "d1": ("acme", "en-US"),
    "d2": ("acme", "en-GB"),
    "d3": ("globex", "en-US"),
    "d4": ("acme", "en-US"),
    "d5": ("acme", "de-DE"),
    "d6": ("acme", "fr-FR"),
}


def survivors_for(predicate: dict) -> set[str]:
    return {
        doc
        for doc, (tenant, locale) in DOCS.items()
        if predicate.items() <= {"tenant": tenant, "locale": locale}.items()
    }


def query(qid: str, locale: str, gold: str) -> dict:
    allowed = [gold] if DOCS[gold][0] == "acme" else []
    return {
        "qid": qid,
        "gold_doc_ids": [gold],
        "eligible_gold_doc_ids": allowed,
        "authorization_predicate": {"tenant": "acme"},
        "filter_predicate": {"locale": locale},
    }


def test_50_percent_exclusion_rate() -> None:
    queries = [
        query("q1", "en-US", "d2"),
        query("q2", "en-US", "d4"),
        query("q3", "en-US", "d6"),
        query("q4", "de-DE", "d5"),
    ]
    result = rate_against_survivors(queries, survivors_for)
    assert result.rate == pytest.approx(0.50)
    assert result.n_queries == 4
    assert {r.qid for r in result.rows if r.gold_excluded} == {"q1", "q3"}


def test_a_document_of_another_tenant_is_not_a_loss() -> None:
    result = rate_against_survivors([query("q5", "en-US", "d3")], survivors_for)
    assert result.n_queries == 0
    assert result.rows[0].reason == "no-gold"


def test_predicate_precision_recall_perfect() -> None:
    pred = [{"tenant": "acme"}, {"locale": "en-US"}]
    gold = [{"tenant": "acme"}, {"locale": "en-US"}]
    m = predicate_precision_recall(pred, gold)
    assert m.precision == pytest.approx(1.0)
    assert m.recall == pytest.approx(1.0)
    assert m.f1 == pytest.approx(1.0)


def test_predicate_precision_recall_partial() -> None:
    pred = [{"tenant": "acme"}, {"locale": "en-US"}]
    gold = [{"tenant": "globex"}, {"locale": "en-US"}]
    m = predicate_precision_recall(pred, gold)
    assert m.precision == pytest.approx(0.5)
    assert m.recall == pytest.approx(0.5)
