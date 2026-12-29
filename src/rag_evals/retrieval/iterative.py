"""Search with several wordings of a question and merge the results, within fixed limits."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from rag_evals.retrieval.hybrid_rrf import fuse_hits
from rag_evals.types import RetrievalHit


@dataclass
class IterativeResult:
    hits: list[RetrievalHit]
    calls: int
    elapsed_ms: float
    stop_reason: str


def retrieve_iteratively(
    queries: Sequence[str],
    retrieve: Callable,
    *,
    predicates: dict[str, object] | None = None,
    max_calls: int = 3,
    max_seconds: float = 10,
    max_query_chars: int = 4000,
    max_tokens: int = 4000,
    count_tokens: Callable[[str], int] = lambda text: len(text.encode("utf-8")),
    limit: int = 10,
) -> IterativeResult:
    """Search for each wording in ``queries`` until a limit is reached, then merge the lists.

    You write the wordings; no model does. The filter in ``predicates`` is the same in each round.
    The time is checked between two searches, so ``retrieve`` needs its own timeout. By default
    the bytes of a query count as its tokens, which is never too low.
    """
    if min(max_calls, max_seconds, max_query_chars, max_tokens, limit) <= 0:
        raise ValueError("Budgets and limit must be positive")
    start = time.monotonic()
    rankings: list[list[RetrievalHit]] = []
    used = tokens = 0
    reason = "queries_exhausted"
    for query in dict.fromkeys(queries):
        if len(rankings) >= max_calls:
            reason = "call_budget"
            break
        if time.monotonic() - start >= max_seconds:
            reason = "time_budget"
            break
        if used + len(query) > max_query_chars:
            reason = "input_budget"
            break
        query_tokens = count_tokens(query)
        if query_tokens < 0:
            raise ValueError("Token count must be nonnegative")
        if tokens + query_tokens > max_tokens:
            reason = "token_budget"
            break
        tokens += query_tokens
        used += len(query)
        rankings.append(retrieve(query, limit=limit, predicates=dict(predicates or {})))
    return IterativeResult(
        fuse_hits(rankings, limit=limit), len(rankings), (time.monotonic() - start) * 1000, reason
    )
