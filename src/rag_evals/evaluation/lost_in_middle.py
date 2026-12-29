"""Does the answer depend on where the right passage stands in the context?

Put the gold passage first, in the middle and last among the same other passages, and
answer the question once for each position.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import fmean

from rag_evals.generation.llm import LLM
from rag_evals.generation.prompts import RAG_SYSTEM, rag_user_prompt
from rag_evals.types import RetrievalHit


@dataclass
class PositionRun:
    position: str  # 'first' | 'middle' | 'last'
    answer: str
    correct: bool


@dataclass
class PositionEvalResult:
    runs: list[PositionRun]
    accuracy_by_position: dict[str, float]


def _arrange(
    gold: RetrievalHit, distractors: Sequence[RetrievalHit], position: str
) -> list[RetrievalHit]:
    if position not in {"first", "middle", "last"}:
        raise ValueError("Unknown context position")
    if position == "first":
        return [gold, *distractors]
    if position == "last":
        return [*distractors, gold]
    middle = len(distractors) // 2
    return [*distractors[:middle], gold, *distractors[middle:]]


def position_stratified_eval(
    query: str,
    gold_chunk: RetrievalHit,
    distractors: Sequence[RetrievalHit],
    *,
    is_correct: Callable[[str], bool],
    llm: LLM | None = None,
    positions: Sequence[str] = ("first", "middle", "last"),
) -> PositionEvalResult:
    llm = llm or LLM()
    runs: list[PositionRun] = []
    for position in positions:
        context = _arrange(gold_chunk, distractors, position)
        answer = llm.ask(rag_user_prompt(query, context), system=RAG_SYSTEM)
        runs.append(PositionRun(position, answer, bool(is_correct(answer))))
    accuracy = {
        position: fmean(run.correct for run in runs if run.position == position)
        for position in positions
    }
    return PositionEvalResult(runs, accuracy)
