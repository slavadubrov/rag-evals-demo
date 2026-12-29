"""Compare chunk settings and embedding models, and with --live two language models.

Each search variant indexes the same first --n-docs documents and answers the same questions.
The results go to report/benchmark.md and report/benchmark.json.
"""

from __future__ import annotations

import itertools
import statistics
import tempfile
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import typer

from rag_evals.config import settings
from rag_evals.data import scifact
from rag_evals.evaluation.generation import FIXTURES, calibrate, load_cases, run_generation
from rag_evals.evaluation.latency import quantiles
from rag_evals.evaluation.llm_judge import averaged_pairwise
from rag_evals.evaluation.provenance import provenance, write_report
from rag_evals.evaluation.report import table
from rag_evals.evaluation.retrieval import evaluate_runs, run_queries
from rag_evals.generation.llm import LLM
from rag_evals.generation.models import Model
from rag_evals.index.qdrant_store import QdrantStore
from rag_evals.ingest.pipeline import dense_dim, ingest
from rag_evals.retrieval.dense import DenseRetriever
from rag_evals.retrieval.hybrid_rrf import HybridRetriever
from rag_evals.retrieval.sparse import SparseRetriever
from rag_evals.types import Document

app = typer.Typer(add_completion=False)

CHUNKING: dict[str, dict[str, Any]] = {
    "recursive_256_32": {"chunk_strategy": "recursive", "target_tokens": 256, "overlap_tokens": 32},
    "recursive_128_16": {"chunk_strategy": "recursive", "target_tokens": 128, "overlap_tokens": 16},
    "recursive_512_64": {"chunk_strategy": "recursive", "target_tokens": 512, "overlap_tokens": 64},
    "structural_256": {"chunk_strategy": "structural", "target_tokens": 256, "overlap_tokens": 0},
}
DEFAULT_CHUNKING = CHUNKING["recursive_256_32"]
DEFAULT_EMBEDDING = "BAAI/bge-small-en-v1.5"
EMBEDDINGS = {
    "bge-small-en-v1.5": DEFAULT_EMBEDDING,
    "all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2",
    "bge-base-en-v1.5": "BAAI/bge-base-en-v1.5",
}
LLM_MODELS = [Model.GPT_5_6_LUNA, Model.GPT_5_6_TERRA]


@dataclass
class IndexBenchResult:
    config: str
    chunking: dict[str, Any]
    embedding: str
    n_chunks: int
    index_secs: float
    recall_at_10: float
    mrr: float
    ndcg_at_10: float
    n_queries: int
    errors: list[dict[str, str]]
    metrics: dict[str, Any]


@dataclass
class LLMBenchResult:
    model: str
    avg_latency_ms: float | None
    p95_latency_ms: float | None
    faithfulness: float | None
    correctness: float | None
    n_attempted: int
    n_failures: int
    n_invalid: int
    details: dict[str, Any]


@dataclass
class PairwiseRow:
    judge: str
    a: str
    b: str
    a_wins: int = 0
    b_wins: int = 0
    ties: int = 0
    n_invalid: int = 0
    n_unpaired: int = 0
    rows: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class BenchmarkReport:
    settings: dict[str, Any]
    chunking_sweep: list[IndexBenchResult] = field(default_factory=list)
    embedding_sweep: list[IndexBenchResult] = field(default_factory=list)
    llm_sweep: list[LLMBenchResult] = field(default_factory=list)
    pairwise: list[PairwiseRow] = field(default_factory=list)


def _select_queries(docs: list[Document], n: int) -> list[dict[str, Any]]:
    """The first ``n`` test queries with a relevant document among ``docs``."""
    ids = {d.doc_id for d in docs}
    rows = [
        {"qid": q.qid, "query": q.text, "gold_doc_ids": sorted(q.gold_doc_ids & ids)}
        for q in scifact.test_queries()
        if q.gold_doc_ids & ids
    ]
    return rows[:n]


@contextmanager
def _temporary_store(embedding_model: str) -> Iterator[QdrantStore]:
    """An empty collection for one variant. It is deleted at the end."""
    name = f"bench_{uuid.uuid4().hex[:8]}"
    with tempfile.TemporaryDirectory() as folder:
        path = None if settings.qdrant_url else folder
        with QdrantStore(collection=name, dense_dim=dense_dim(embedding_model), path=path) as store:
            store.ensure_collection()
            try:
                yield store
            finally:
                store.client.delete_collection(name)


def score_variant(
    name: str,
    docs: list[Document],
    rows: list[dict[str, Any]],
    *,
    chunking: dict[str, Any] = DEFAULT_CHUNKING,
    embedding_model: str = DEFAULT_EMBEDDING,
) -> IndexBenchResult:
    """Index ``docs`` with these settings and search for every query with hybrid search."""
    print(f"{name}: indexing {len(docs)} documents")
    with _temporary_store(embedding_model) as store:
        started = time.perf_counter()
        n_chunks = ingest(docs, store=store, embedding_model=embedding_model, **chunking)
        index_secs = time.perf_counter() - started
        dense = DenseRetriever(store=store, model_name=embedding_model)
        retrieve = HybridRetriever(dense, SparseRetriever(store=store))
        search = run_queries(rows, retrieve, limit=30)
    metrics = evaluate_runs(search.runs, {r["qid"]: r["gold_doc_ids"] for r in rows}, k=10)
    return IndexBenchResult(
        config=name,
        chunking=chunking,
        embedding=embedding_model,
        n_chunks=n_chunks,
        index_secs=round(index_secs, 1),
        recall_at_10=metrics.recall_at_k,
        mrr=metrics.mrr,
        ndcg_at_10=metrics.ndcg_at_k,
        n_queries=metrics.n_queries,
        errors=search.errors,
        metrics=asdict(metrics),
    )


def llm_sweep(n_cases: int) -> tuple[list[LLMBenchResult], list[PairwiseRow]]:
    """Let both models answer the same questions, then let a judge compare the answers."""
    cases = load_cases(FIXTURES / "generation.jsonl", "heldout")[:n_cases]
    outputs = {}
    results = []
    for model in LLM_MODELS:
        judge = LLM(settings.rag_evals_judge_model, mode="live")
        result = run_generation(generator=LLM(model, mode="live"), judge=judge, limit=len(cases))
        outputs[model] = {r["qid"]: r["answer"] for r in result["rows"] if r["status"] == "ok"}
        durations = [r["latency_ms"] for r in result["rows"] if r.get("latency_ms") is not None]
        metrics = result["metrics"]
        results.append(
            LLMBenchResult(
                model=str(model),
                avg_latency_ms=statistics.fmean(durations) if durations else None,
                p95_latency_ms=quantiles(durations).p95 if durations else None,
                faithfulness=metrics["faithfulness"]["mean"],
                correctness=metrics["correctness"]["mean"],
                n_attempted=result["n_attempted"],
                n_failures=result["n_failures"],
                n_invalid=sum(m.get("n_invalid", 0) for m in metrics.values()),
                details=result,
            )
        )
    comparisons = [
        _compare_answers(cases, a, b, outputs[a], outputs[b])
        for a, b in itertools.combinations(LLM_MODELS, 2)
    ]
    return results, comparisons


def _compare_answers(
    cases: list[dict[str, Any]],
    a: str,
    b: str,
    answers_a: dict[str, str],
    answers_b: dict[str, str],
) -> PairwiseRow:
    judge = LLM(settings.rag_evals_third_judge, mode="live")
    out = PairwiseRow(judge.model, str(a), str(b))
    for case in cases:
        qid = case["qid"]
        if qid not in answers_a or qid not in answers_b:
            out.n_unpaired += 1
            continue
        context = "\n\n".join(f"[{h['doc_id']}] {h['text']}" for h in case["context"])
        verdict = averaged_pairwise(
            case["query"],
            answers_a[qid],
            answers_b[qid],
            llm=judge,
            context_a=context,
            context_b=context,
        )
        out.a_wins += verdict.winner == "A"
        out.b_wins += verdict.winner == "B"
        out.ties += verdict.winner == "TIE"
        out.n_invalid += verdict.status != "ok"
        out.rows.append({"qid": qid, **asdict(verdict)})
    return out


def render_markdown(result: BenchmarkReport) -> str:
    lines = ["# RAG benchmark", ""]
    header = ["variant", "chunks", "seconds", "Recall@10", "nDCG@10", "MRR", "failed queries"]
    for title, rows in (
        ("Chunk settings", result.chunking_sweep),
        ("Embedding models", result.embedding_sweep),
    ):
        if rows:
            lines += [f"## {title}", "", f"{rows[0].n_queries} queries.", ""]
            lines += table(
                header,
                [
                    [
                        r.config,
                        r.n_chunks,
                        round(r.index_secs),
                        r.recall_at_10,
                        r.ndcg_at_10,
                        r.mrr,
                        len(r.errors),
                    ]
                    for r in rows
                ],
            )
    if result.llm_sweep:
        lines += ["## Language models", ""]
        lines += table(
            ["model", "questions", "failed", "invalid verdicts", "faithfulness", "correctness 1-5"],
            [
                [r.model, r.n_attempted, r.n_failures, r.n_invalid, r.faithfulness, r.correctness]
                for r in result.llm_sweep
            ],
        )
    for r in result.pairwise:
        lines += [
            f"{r.judge} compared the answers in both orders: {r.a} won {r.a_wins}, {r.b} won "
            f"{r.b_wins}, {r.ties} ties, {r.n_invalid} invalid, {r.n_unpaired} without a pair.",
            "",
        ]
    return "\n".join(lines)


@app.command()
def main(
    n_docs: int = typer.Option(800, min=1, help="Index the first N documents of SciFact."),
    n_queries: int = typer.Option(30, min=1, help="Use at most N queries."),
    n_llm_queries: int = typer.Option(5, min=1, help="With --live: use at most N questions."),
    skip_chunking: bool = False,
    skip_embedding: bool = False,
    skip_llm: bool = False,
    live: bool = typer.Option(False, help="Compare two OpenAI models too. This costs money."),
    out: Path = typer.Option(Path("report"), help="Folder for the report."),  # noqa: B008
) -> None:
    """Compare chunk settings, embedding models and, with --live, language models."""
    result = BenchmarkReport({"n_docs": n_docs, "n_queries": n_queries})
    inputs = {}
    if not (skip_chunking and skip_embedding):
        docs = list(itertools.islice(scifact.documents(), n_docs))
        rows = _select_queries(docs, n_queries)
        inputs = {"corpus": [asdict(d) for d in docs], "queries": rows}
        if not skip_chunking:
            result.chunking_sweep = [
                score_variant(name, docs, rows, chunking=chunking)
                for name, chunking in CHUNKING.items()
            ]
        if not skip_embedding:
            result.embedding_sweep = [
                score_variant(name, docs, rows, embedding_model=model)
                for name, model in EMBEDDINGS.items()
            ]
    if live and not skip_llm:
        result.settings["calibration"] = calibrate(LLM(settings.rag_evals_judge_model, mode="live"))
        result.llm_sweep, result.pairwise = llm_sweep(n_llm_queries)
    result.settings["provenance"] = provenance(inputs)
    markdown = render_markdown(result)
    write_report(out / "benchmark.md", asdict(result), markdown)
    typer.echo(markdown)
    typer.echo(f"Saved: {out / 'benchmark.md'} and {out / 'benchmark.json'}")
    failed = (
        any(r.errors for r in result.chunking_sweep + result.embedding_sweep)
        or any(r.n_failures or r.n_invalid for r in result.llm_sweep)
        or any(r.n_invalid or r.n_unpaired for r in result.pairwise)
    )
    if failed:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
