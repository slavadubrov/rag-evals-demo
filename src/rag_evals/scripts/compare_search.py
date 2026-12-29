"""Compare dense, BM25 and hybrid search on the SciFact queries.

Hybrid search merges the other two lists. The report counts the queries that the merge helps and
the queries that it hurts, and prints them. The JSON file has the place of the first relevant
document for every query.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import typer

from rag_evals.config import settings
from rag_evals.evaluation.generation import load_cases
from rag_evals.evaluation.provenance import provenance, write_report
from rag_evals.evaluation.report import table
from rag_evals.evaluation.retrieval import evaluate_runs, run_queries
from rag_evals.index.qdrant_store import QdrantStore
from rag_evals.ingest.pipeline import open_index
from rag_evals.retrieval.dense import DenseRetriever
from rag_evals.retrieval.hybrid_rrf import HybridRetriever
from rag_evals.retrieval.sparse import SparseRetriever

app = typer.Typer(add_completion=False)

K = 10
RESULTS = 50  # per search; hybrid search merges 50 results of each kind too
GROUPS = {
    "both searches": (True, True),
    "only dense": (True, False),
    "only bm25": (False, True),
    "neither": (False, False),
}


def first_place(found: Sequence[str], gold: Collection[str]) -> int | None:
    """The place of the first relevant document. Two chunks of one document count once."""
    places = (place for place, doc in enumerate(dict.fromkeys(found), start=1) if doc in gold)
    return next(places, None)


def _in_first_ten(place: int | None) -> bool:
    return place is not None and place <= K


def compare(store: QdrantStore, rows: list[dict[str, Any]]) -> dict[str, Any]:
    dense, bm25 = DenseRetriever(store=store), SparseRetriever(store=store)
    searches = {"dense": dense, "bm25": bm25, "hybrid": HybridRetriever(dense, bm25)}
    gold = {row["qid"]: row["gold_doc_ids"] for row in rows}
    metrics, places = {}, {}
    for name, retrieve in searches.items():
        search = run_queries(rows, retrieve, limit=RESULTS)
        if search.errors:
            raise RuntimeError(f"{len(search.errors)} {name} searches failed: {search.errors[0]}")
        metrics[name] = asdict(evaluate_runs(search.runs, gold, k=K))
        places[name] = {qid: first_place(search.runs[qid], gold[qid]) for qid in gold}
    queries = [{"qid": qid, **{name: places[name][qid] for name in searches}} for qid in gold]
    return {"k": K, "metrics": metrics, "merge": _merge_effect(queries), "queries": queries}


def _merge_effect(queries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Who had a relevant document in the first ten, and does the merged list have it too?"""
    counts = Counter(
        tuple(_in_first_ten(q[name]) for name in ("dense", "bm25", "hybrid")) for q in queries
    )
    return [
        {
            "found_by": name,
            "queries": counts[(*found, True)] + counts[(*found, False)],
            "hybrid_finds": counts[(*found, True)],
            "hybrid_misses": counts[(*found, False)],
        }
        for name, found in GROUPS.items()
    ]


def _changed(result: dict[str, Any], rows: list[dict[str, Any]]) -> list[list[Any]]:
    """The queries where dense search alone gives another result. The lost ones come first."""
    text = {row["qid"]: row["query"] for row in rows}
    changed = [
        [*(q[name] or f"not in {RESULTS}" for name in ("dense", "bm25", "hybrid")), text[q["qid"]]]
        for q in result["queries"]
        if _in_first_ten(q["dense"]) != _in_first_ten(q["hybrid"])
    ]
    return sorted(changed, key=lambda row: isinstance(row[0], str) or row[0] > K)


def render_markdown(result: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    k = result["k"]
    searches = []
    for name, metrics in result["metrics"].items():
        found = sum(_in_first_ten(q[name]) for q in result["queries"])
        searches.append([name, found, metrics["recall_at_k"], metrics["ndcg_at_k"]])
    groups = [list(group.values()) for group in result["merge"]]
    lines = [
        "# Dense, BM25 and hybrid search",
        "",
        f'{len(result["queries"])} queries. "Found" means: a relevant document is among the first {k}.',
        "",
        *table(["search", "found", f"Recall@{k}", f"nDCG@{k}"], searches),
        "## What the merge changed",
        "",
        *table(["found by", "queries", "hybrid finds", "hybrid misses"], groups),
    ]
    if changed := _changed(result, rows):
        lines += [
            "## Queries that the merge changed",
            "",
            "The place of the first relevant document in each search:",
            "",
            *table(["dense", "bm25", "hybrid", "query"], changed),
        ]
    return "\n".join(lines)


@app.command()
def main(
    limit: int = typer.Option(0, min=0, help="Use only the first N queries. 0 means all."),
    report_path: Path = typer.Option(Path("report/search.md"), "--report"),  # noqa: B008
) -> None:
    """Compare dense, BM25 and hybrid search on the same queries."""
    try:
        with open_index() as store:
            rows = load_cases(settings.golden_dir / "retrieval.jsonl")[: limit or None]
            result = compare(store, rows)
    except (ValueError, RuntimeError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    markdown = render_markdown(result, rows)
    write_report(report_path, {"provenance": provenance(rows), **result}, markdown)
    typer.echo(markdown)
    typer.echo(f"Saved: {report_path} and {report_path.with_suffix('.json')}")


if __name__ == "__main__":
    app()
