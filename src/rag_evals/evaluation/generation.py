"""Score answers to labeled questions. Each question brings its own passages.

The passages do not come from the search, so a bad search cannot lower these scores. The search
has its own suite with SciFact.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from statistics import fmean
from typing import Any

from rag_evals.config import ROOT
from rag_evals.evaluation.answer import abstains, deterministic_metrics
from rag_evals.evaluation.context import citation_support, coverage
from rag_evals.evaluation.faithfulness import faithfulness, llm_verify
from rag_evals.evaluation.llm_judge import pointwise
from rag_evals.evaluation.provenance import provenance
from rag_evals.evaluation.statistics import bootstrap_mean
from rag_evals.generation.llm import LLM
from rag_evals.generation.prompts import format_context
from rag_evals.generation.rag import run_rag
from rag_evals.types import RetrievalHit

FIXTURES = ROOT / "data" / "fixtures"

CODE_METRICS = (
    "exact_match",
    "token_f1",
    "nugget_lexical_coverage",
    "abstention_correct",
    "citation_id_validity",
    "citation_gold_recall",
)
JUDGE_METRICS = (
    "faithfulness",
    "relevance",
    "correctness",
    "nugget_semantic_coverage",
    "context_nugget_recall",
    "citation_set_support",
)
REQUIRED_FIELDS = {
    "qid",
    "split",
    "query",
    "context",
    "reference_answers",
    "nuggets",
    "answerable",
    "fixture_answer",
    "gold_doc_ids",
}


def load_cases(path: Path, split: str | None = None) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len({r.get("qid", i) for i, r in enumerate(rows)}) != len(rows):
        raise ValueError("Duplicate query IDs")
    return [r for r in rows if split is None or r["split"] == split]


def validate_cases(rows: list[dict]) -> None:
    """Find mistakes in the labels before a call costs money."""
    for row in rows:
        if mistake := _label_mistake(row):
            raise ValueError(f"Question {row.get('qid', '?')}: {mistake}")


def _label_mistake(row: dict) -> str | None:
    if missing := REQUIRED_FIELDS - row.keys():
        return f"missing {', '.join(sorted(missing))}"
    if row["split"] not in {"calibration", "heldout"}:
        return "split must be calibration or heldout"
    if type(row["answerable"]) is not bool:
        return "answerable must be true or false"
    ids = [h["doc_id"] for h in row["context"]]
    if len(set(ids)) != len(ids):
        return "two passages have the same doc_id"
    if unknown := set(row["gold_doc_ids"]) - set(ids):
        return f"gold_doc_ids without a passage: {', '.join(sorted(unknown))}"
    if row["answerable"] and not (
        row["reference_answers"] and row["nuggets"] and row["gold_doc_ids"]
    ):
        return "an answerable question needs reference_answers, nuggets and gold_doc_ids"
    if any(not wordings or not all(w.strip() for w in wordings) for wordings in row["nuggets"]):
        return "a nugget has an empty wording"
    return None


def calibrate(judge: LLM) -> dict:
    """Let the judge check six claims whose right verdict is known."""
    rows = load_cases(FIXTURES / "calibration.jsonl")
    scored = []
    for row in rows:
        verdict = llm_verify([row["claim"]], row["context"], llm=judge)[0]
        scored.append({**row, "predicted": verdict.supported, "status": verdict.status})
    valid = [r for r in scored if r["predicted"] is not None]
    return {
        "n_attempted": len(rows),
        "n_invalid": len(rows) - len(valid),
        "accuracy_valid": fmean(r["predicted"] == r["supported"] for r in valid) if valid else None,
        "agreement_all_attempts": sum(r["predicted"] == r["supported"] for r in valid) / len(rows),
        "label_source": "hand-authored logical fixtures; not a human-panel study",
        "rows": scored,
    }


def judge_answer(row: dict, answer: str, hits: list[RetrievalHit], judge: LLM) -> dict[str, dict]:
    """The six judge metrics for one answer. An answer with one claim costs eight calls."""
    context = format_context(hits)
    passages = [{"doc_id": h.doc_id, "text": h.text} for h in hits]
    reference = json.dumps({"answers": row["reference_answers"], "answerable": row["answerable"]})
    return {
        "nugget_semantic_coverage": coverage(answer, row["nuggets"], judge),
        "context_nugget_recall": coverage(context, row["nuggets"], judge),
        "citation_set_support": citation_support(answer, passages, judge),
        "faithfulness": asdict(faithfulness(answer, context, llm=judge)),
        "relevance": asdict(
            pointwise(
                row["query"],
                answer,
                context=context,
                criterion="answer relevance to the question, including appropriate abstention",
                llm=judge,
            )
        ),
        "correctness": asdict(
            pointwise(
                row["query"],
                answer,
                context=context,
                reference=reference,
                criterion="correctness and completeness against reference and evidence; abstain if insufficient or conflicting",
                llm=judge,
            )
        ),
    }


def run_generation(
    *,
    generator: LLM,
    judge: LLM,
    path: Path = FIXTURES / "generation.jsonl",
    split: str = "heldout",
    limit: int | None = None,
    replay: bool = False,
    sgr: bool = True,
) -> dict:
    """Score one answer per question. ``replay`` scores the stored answers and calls no model."""
    all_rows = load_cases(path)
    validate_cases(all_rows)
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    rows = [r for r in all_rows if r["split"] == split][:limit]
    if not rows:
        raise ValueError("No generation cases selected")
    out = [_score_row(row, generator, judge, replay=replay, sgr=sgr) for row in rows]
    valid = [r for r in out if r["status"] == "ok"]
    return {
        "provenance": provenance(rows),
        "population": "fixed-context synthetic QA",
        "split": split,
        "replay": replay,
        "generation_mode": "sgr" if sgr else "text",
        "generator": generator.model,
        "judge": judge.model,
        "same_provider_judge": True,
        "n_attempted": len(rows),
        "n_scored": len(valid),
        "n_failures": len(rows) - len(valid),
        "metrics": _summarise(valid, with_judge=not replay),
        "rows": out,
        "calls": {"generator": generator.calls, "judge": judge.calls},
    }


def _score_row(row: dict, generator: LLM, judge: LLM, *, replay: bool, sgr: bool) -> dict[str, Any]:
    """Get one answer and score it. An error is kept as status "error" and ends nothing."""
    item: dict[str, Any] = {"qid": row["qid"], "status": "error", "answerable": row["answerable"]}
    hits = [RetrievalHit(score=0.0, **h) for h in row["context"]]
    try:
        answer, latency_ms = row["fixture_answer"], None
        if not replay:
            rag = run_rag(row["qid"], row["query"], lambda _query: hits, llm=generator, sgr=sgr)
            answer, latency_ms, hits = rag.answer, rag.latency_ms, rag.context
        item.update(
            answer=answer,
            latency_ms=latency_ms,
            abstained=abstains(answer),
            deterministic=deterministic_metrics(answer, row),
        )
        if not replay:
            item.update(judge_answer(row, answer, hits, judge))
        item["status"] = "ok"
    except Exception as exc:
        item["error_type"] = type(exc).__name__
    return item


def _summarise(rows: list[dict], *, with_judge: bool) -> dict[str, dict]:
    """Mean and 95% interval of each metric over the answers that have a score."""
    metrics = {key: _mean([r["deterministic"][key] for r in rows]) for key in CODE_METRICS}
    if with_judge:
        for key in JUDGE_METRICS:
            metrics[key] = _mean([r[key]["score"] for r in rows]) | {
                "n_invalid": sum(r[key]["status"] == "invalid" for r in rows),
                "n_not_applicable": sum(r[key]["status"] == "not_applicable" for r in rows),
            }
    return metrics


def _mean(scores: list[float | None]) -> dict[str, Any]:
    values = [s for s in scores if s is not None]
    return {
        "mean": fmean(values) if values else None,
        "n_scored": len(values),
        "ci95": bootstrap_mean(values) if values else None,
    }
