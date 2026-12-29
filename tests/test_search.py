"""Search over an index: failed queries, the comparison and the benchmark."""

import json

import pytest

from rag_evals.data import golden
from rag_evals.data.metadata import synthesize
from rag_evals.evaluation.retrieval import evaluate_runs, run_queries
from rag_evals.ingest.pipeline import build_index, open_index
from rag_evals.scripts import benchmark, compare_search
from rag_evals.types import RetrievalHit


def test_a_failed_query_is_missing_and_not_an_empty_result():
    def retrieve(query, *, limit):
        if query == "bad":
            raise TimeoutError
        return [RetrievalHit("d1", 1.0)]

    rows = [{"qid": "q1", "query": "good"}, {"qid": "q2", "query": "bad"}]
    search = run_queries(rows, retrieve, limit=10)
    assert search.errors == [{"qid": "q2", "error_type": "TimeoutError"}]
    metrics = evaluate_runs(search.runs, {"q1": ["d1"], "q2": ["d1"]}, k=10)
    assert (metrics.n_missing, metrics.recall_at_k) == (1, 0.5)


def test_compare_counts_what_the_merge_changed(word_models, small_corpus):
    build_index(small_corpus)
    rows = [json.loads(line) for line in golden.build_retrieval().read_text().splitlines()]
    with open_index() as store:
        result = compare_search.compare(store, rows)
    assert result["queries"][0] == {"qid": "q1", "dense": 1, "bm25": 1, "hybrid": 1}
    assert result["merge"][0] == {
        "found_by": "both searches",
        "queries": 3,
        "hybrid_finds": 3,
        "hybrid_misses": 0,
    }
    assert "| hybrid | 3     | 1.000     |" in compare_search.render_markdown(result, rows)


def test_compare_prints_the_lost_queries_first():
    rows = [{"qid": qid, "query": f"query {qid}"} for qid in ("same", "helped", "hurt")]
    places = [("same", 1, 2, 1), ("helped", None, 1, 5), ("hurt", 1, None, 11)]
    queries = [dict(zip(("qid", "dense", "bm25", "hybrid"), p, strict=True)) for p in places]
    assert compare_search._changed({"queries": queries}, rows) == [
        [1, "not in 50", 11, "query hurt"],
        ["not in 50", 1, 5, "query helped"],
    ]


def test_first_place_counts_documents_and_not_chunks():
    assert compare_search.first_place(["d1", "d1", "d2"], {"d2"}) == 2
    assert compare_search.first_place(["d1"], {"d2"}) is None


def test_benchmark_variant_uses_a_temporary_index(word_models, small_corpus, folders):
    rows = benchmark._select_queries(small_corpus[:3], 10)
    assert [row["gold_doc_ids"] for row in rows] == [["d1"], ["d2"], ["d3"]]
    result = benchmark.score_variant("small", small_corpus[:3], rows)
    assert (result.n_chunks, result.n_queries, result.recall_at_10) == (3, 3, 1)
    assert list(folders.iterdir()) == []


@pytest.mark.parametrize("seed", [7, 8])
def test_only_marked_filters_are_wrong(small_corpus, seed):
    rows = map(json.loads, golden.build_filter_aware(seed).read_text().splitlines())
    for row in rows:
        right = synthesize(row["gold_doc_ids"][0])
        assert row["authorization_predicate"] == {"tenant": right["tenant"]}
        assert row["corrupted"] != (row["filter_predicate"].items() <= right.items())
