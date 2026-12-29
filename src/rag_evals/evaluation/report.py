"""Turn the result of a run into a Markdown report."""

from __future__ import annotations

from typing import Any

ANSWER_NAMES = {  # key in the JSON file: name in the report
    "exact_match": "Exact match",
    "token_f1": "Word overlap",
    "nugget_lexical_coverage": "Expected fact",
    "abstention_correct": "Refusal",
    "citation_id_validity": "Source exists",
    "citation_gold_recall": "Right source",
    "faithfulness": "Faithfulness",
    "citation_set_support": "Citation support",
    "nugget_semantic_coverage": "Expected fact, by meaning",
    "context_nugget_recall": "Expected fact in the passages",
    "relevance": "Relevance, 1 to 5",
    "correctness": "Correctness, 1 to 5",
}


def table(header: list[str], rows: list[list[Any]]) -> list[str]:
    """The lines of a Markdown table and an empty line, with aligned columns for the terminal."""
    cells = [[_cell(value) for value in row] for row in (header, *rows)]
    widths = [min(40, max(map(len, column))) for column in zip(*cells, strict=True)]
    cells.insert(1, ["-" * width for width in widths])
    return [f"| {' | '.join(map(str.ljust, row, widths))} |" for row in cells] + [""]


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def _retrieval(result: dict[str, Any]) -> list[str]:
    k = result["k"]
    names = {
        "recall_at_k": f"Recall@{k}",
        "precision_at_k": f"Precision@{k}",
        "hit_rate_at_k": f"Hit@{k}",
        "ndcg_at_k": f"nDCG@{k}",
        "mrr": "MRR",
        "map": "MAP",
        "coverage": "Coverage",
    }
    return [
        "## Search",
        "",
        f"Hybrid search, {result['n_queries']} queries, {result['n_missing']} without a result.",
        "",
        *table(["metric", "value"], [[name, result[key]] for key, name in names.items()]),
    ]


def _filters(result: dict[str, Any]) -> list[str]:
    lines = [
        "## Filters",
        "",
        f"The filter removed every relevant document for {result['n_excluded']} of "
        f"{result['n_queries']} queries: false-exclusion rate {result['rate']:.1%}.",
    ]
    if clean := result.get("clean"):
        lines.append(
            f"For the {clean['n_queries']} queries with a right filter it was {clean['n_excluded']}."
        )
    return [*lines, ""]


def _latency(stages: dict[str, Any]) -> list[str]:
    rows = [
        [stage, *(f"{stats[q]:.0f}" for q in ("p50", "p95", "p99"))]
        for stage, stats in stages.items()
    ]
    return ["## Latency in milliseconds", "", *table(["stage", "p50", "p95", "p99"], rows)]


def _calibration(result: dict[str, Any]) -> list[str]:
    right = round(result["agreement_all_attempts"] * result["n_attempted"])
    return [
        "## Test of the judge",
        "",
        f"The judge was right on {right} of {result['n_attempted']} claims with a known verdict; "
        f"{result['n_invalid']} of its verdicts were invalid.",
        "",
    ]


def _generation(result: dict[str, Any]) -> list[str]:
    source = "stored answers, no model was called" if result["replay"] else result["generator"]
    metrics = result["metrics"]
    rows = [
        [name, metrics[key]["mean"], metrics[key]["n_scored"], metrics[key].get("n_invalid", 0)]
        for key, name in ANSWER_NAMES.items()
        if key in metrics
    ]
    return [
        "## Answers",
        "",
        f"{result['n_attempted']} questions, {result['n_failures']} failed ({source}).",
        "",
        *table(["check", "mean", "answers scored", "invalid"], rows),
    ]


def _gates(gates: list[dict[str, Any]]) -> list[str]:
    rows = [
        [g["name"], g["observed"], g["threshold"], "pass" if g["pass"] else "FAIL"] for g in gates
    ]
    return ["## Limits", "", *table(["count or score", "observed", "limit", "result"], rows)]


SECTIONS = {
    "retrieval": _retrieval,
    "filter_exclusion": _filters,
    "latency": _latency,
    "calibration": _calibration,
    "generation": _generation,
    "gates": _gates,
}


def render_markdown(suite: dict[str, Any]) -> str:
    lines = ["# RAG evaluation", ""]
    for key, section in SECTIONS.items():
        if suite.get(key):
            lines += section(suite[key])
    return "\n".join(lines)
