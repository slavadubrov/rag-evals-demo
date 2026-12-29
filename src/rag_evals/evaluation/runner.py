"""Run one suite or all of them, write a report, and exit with 1 if a check fails.

Two kinds of checks end up in ``gates``. A failed call or a missing result always fails. The limits
for quality (recall, faithfulness and others) count only with ``--quality-gates``.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import typer

from rag_evals.config import settings
from rag_evals.evaluation import latency, report
from rag_evals.evaluation.filter_exclusion import rate_against_survivors
from rag_evals.evaluation.generation import calibrate, load_cases, run_generation
from rag_evals.evaluation.provenance import provenance, write_report
from rag_evals.evaluation.retrieval import evaluate_runs, run_queries
from rag_evals.generation.llm import LLM
from rag_evals.index.qdrant_store import QdrantStore
from rag_evals.ingest.pipeline import open_index
from rag_evals.retrieval.dense import DenseRetriever
from rag_evals.retrieval.hybrid_rrf import HybridRetriever
from rag_evals.retrieval.sparse import SparseRetriever

app = typer.Typer(add_completion=False)
SUITES = {"all", "retrieval", "filter", "generation", "offline"}


def run_suite(
    *,
    suite: str = "all",
    limit: int | None = None,
    k: int = 10,
    live: bool = False,
    quality_gates: bool = False,
    generator_model: str | None = None,
    judge_model: str | None = None,
) -> dict[str, Any]:
    if suite not in SUITES:
        raise ValueError(f"Unknown suite {suite}; choose {sorted(SUITES)}")
    if k <= 0 or (limit is not None and limit <= 0):
        raise ValueError("k and limit must be positive")
    if live and suite == "offline":
        raise ValueError("offline suite cannot make live calls")
    out: dict[str, Any] = {"suite": suite, "quality_gates_enabled": quality_gates}
    inputs = {}
    if suite in {"all", "retrieval", "filter"}:
        with open_index() as store:
            if suite in {"all", "retrieval"}:
                rows = inputs["retrieval"] = _golden_rows("retrieval.jsonl", limit)
                out |= _score_search(store, rows, k)
            if suite in {"all", "filter"}:
                rows = inputs["filter"] = _golden_rows("filter_aware.jsonl", limit)
                out["filter_exclusion"] = _score_filters(store, rows)
    if suite in {"all", "generation", "offline"}:
        mode = "live" if live else "mock"
        generator = LLM(generator_model or settings.rag_evals_default_model, mode=mode)
        judge = LLM(judge_model or settings.rag_evals_judge_model, mode=mode)
        if live:
            out["calibration"] = calibrate(judge)
        out["generation"] = run_generation(
            generator=generator, judge=judge, limit=limit, replay=not live
        )
    out["provenance"] = provenance(inputs)
    out["gates"] = _check_gates(out)
    return out


def _golden_rows(name: str, limit: int | None) -> list[dict]:
    path = settings.golden_dir / name
    if not path.exists():
        raise ValueError(f"{path} is missing. Run `make golden` to write it again.")
    rows = load_cases(path)[:limit]
    if not rows:
        raise ValueError(f"{path} has no queries")
    return rows


def _score_search(store: QdrantStore, rows: list[dict], k: int) -> dict[str, Any]:
    """Hybrid search over SciFact. MRR and MAP look at three times as many results as k."""
    retrieve = HybridRetriever(DenseRetriever(store=store), SparseRetriever(store=store))
    search = run_queries(rows, retrieve, limit=k * 3)
    gold = {row["qid"]: row["gold_doc_ids"] for row in rows}
    stages = latency.summarise([search.tracer])
    return {
        "retrieval": {**asdict(evaluate_runs(search.runs, gold, k=k)), "errors": search.errors},
        "latency": {stage: asdict(stats) for stage, stats in stages.items()},
    }


def _score_filters(store: QdrantStore, rows: list[dict]) -> dict[str, Any]:
    """The rate over all queries, and over the queries whose filter is right ("clean")."""
    clean = [row for row in rows if not row.get("corrupted", False)]
    return {
        **asdict(rate_against_survivors(rows, store.survivor_ids)),
        "population": "synthetic non-security predicate corruption",
        "clean": asdict(rate_against_survivors(clean, store.survivor_ids)),
    }


def _check_gates(suite: dict[str, Any]) -> list[dict[str, Any]]:
    gates: list[dict[str, Any]] = []
    quality = suite.get("quality_gates_enabled")

    def gate(name: str, observed: float | None, limit: float, *, maximum: bool = False) -> None:
        passed = observed is not None and (observed <= limit if maximum else observed >= limit)
        gates.append({"name": name, "observed": observed, "threshold": limit, "pass": passed})

    if search := suite.get("retrieval"):
        gate("Queries without a result", search["n_missing"], 0, maximum=True)
        if quality and search["k"] == 10:
            gate("Recall@10", search["recall_at_k"], settings.threshold_recall_at_10)
        if quality:
            gate("MRR", search["mrr"], settings.threshold_mrr)
    if quality and (filters := suite.get("filter_exclusion")):
        clean = filters["clean"]
        rate = clean["rate"] if clean["n_queries"] else None
        limit = settings.threshold_filter_false_exclusion
        gate("False exclusion with right filters", rate, limit, maximum=True)
    if answers := suite.get("generation"):
        gate("Failed answers", answers["n_failures"], 0, maximum=True)
        if not answers["replay"]:
            metrics = answers["metrics"]
            invalid = sum(m.get("n_invalid", 0) for m in metrics.values())
            gate("Invalid judgments", invalid, 0, maximum=True)
            if quality:
                gate(
                    "Faithfulness", metrics["faithfulness"]["mean"], settings.threshold_faithfulness
                )
    if calibration := suite.get("calibration"):
        gate("Invalid judgments of the test claims", calibration["n_invalid"], 0, maximum=True)
    return gates


@app.command()
def main(
    suite: str = typer.Option("all", help="all, retrieval, filter, generation or offline"),
    limit: int = typer.Option(0, min=0, help="Score only the first N questions. 0 means all."),
    report_path: Path | None = typer.Option(  # noqa: B008
        None, "--report", help="Default: report/<suite>.md. A .json file goes next to it."
    ),
    k: int = typer.Option(10, min=1, help="How many search results count."),
    live: bool = typer.Option(False, help="Call OpenAI to answer and to judge. This costs money."),
    quality_gates: bool = typer.Option(False, help="Fail below the THRESHOLD_* limits in .env."),
    generator_model: str | None = typer.Option(None, help="The model that answers."),
    judge_model: str | None = typer.Option(None, help="The model that scores the answers."),
) -> None:
    """Score the search, the filters and the answers."""
    try:
        result = run_suite(
            suite=suite,
            limit=limit or None,
            k=k,
            live=live,
            quality_gates=quality_gates,
            generator_model=generator_model,
            judge_model=judge_model,
        )
    except (ValueError, RuntimeError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    markdown = report.render_markdown(result)
    report_path = report_path or Path("report") / f"{suite}.md"
    write_report(report_path, result, markdown)
    typer.echo(markdown)
    typer.echo(f"Saved: {report_path} and {report_path.with_suffix('.json')}")
    if any(not gate["pass"] for gate in result["gates"]):
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
