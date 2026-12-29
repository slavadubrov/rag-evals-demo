"""Write the two query files that the search suites read.

- ``retrieval.jsonl``: qid, query and the ids of the relevant ("gold") documents.
- ``filter_aware.jsonl``: the same rows with an access filter and a search filter. About 30% of
  the search filters are wrong on purpose, so that the filter suite has something to find.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from rag_evals.config import settings
from rag_evals.data import scifact
from rag_evals.data.metadata import DOMAINS, LOCALES, synthesize

WRONG_FILTER_SHARE = 0.3
SEARCH_FIELDS = {"locale": LOCALES, "domain": DOMAINS}


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def build_retrieval() -> Path:
    rows = [
        {"qid": q.qid, "query": q.text, "gold_doc_ids": sorted(q.gold_doc_ids)}
        for q in scifact.test_queries()
    ]
    return _write_jsonl(settings.golden_dir / "retrieval.jsonl", rows)


def build_filter_aware(seed: int = 7) -> Path:
    """Give each query filters that fit its first gold document, and make some of them wrong.

    The access filter (tenant) is always right. The search filter is the locale or the domain.
    """
    rng = random.Random(seed)
    rows: list[dict] = []
    for q in scifact.test_queries():
        gold = sorted(q.gold_doc_ids)
        meta = synthesize(gold[0])
        field = rng.choice(list(SEARCH_FIELDS))
        value = meta[field]
        corrupted = rng.random() < WRONG_FILTER_SHARE
        if corrupted:
            value = rng.choice([v for v in SEARCH_FIELDS[field] if v != value])
        rows.append(
            {
                "qid": q.qid,
                "query": q.text,
                "gold_doc_ids": gold,
                "filter_predicate": {field: value},
                "corrupted": corrupted,
                "authorization_predicate": {"tenant": meta["tenant"]},
                "eligible_gold_doc_ids": [
                    d for d in gold if synthesize(d)["tenant"] == meta["tenant"]
                ],
            }
        )
    return _write_jsonl(settings.golden_dir / "filter_aware.jsonl", rows)


def build_all() -> dict[str, Path]:
    return {"retrieval": build_retrieval(), "filter_aware": build_filter_aware()}


def main() -> None:
    for path in build_all().values():
        print(f"{path.name}: {len(path.read_text().splitlines())} queries")


if __name__ == "__main__":
    main()
