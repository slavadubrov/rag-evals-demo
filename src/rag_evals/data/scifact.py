"""SciFact in the BEIR version: 5,183 abstracts and 300 test queries with relevant documents.

The first call downloads a fixed revision to ``data/cache``. To use your own corpus, replace
``documents()`` and ``test_queries()``.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from rag_evals.config import settings
from rag_evals.data.metadata import synthesize
from rag_evals.types import Document, Query

CORPUS_REPO = "BeIR/scifact"
QUERIES_REPO = "BeIR/scifact"
QRELS_REPO = "BeIR/scifact-qrels"
CORPUS_REVISION = "b3b5335604bf5ee3c4447671af975ea25143d4f5"
QRELS_REVISION = "2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029"


def _cache_path(name: str) -> Path:
    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    revision = QRELS_REVISION if name == "qrels" else CORPUS_REVISION
    return settings.cache_dir / f"scifact-{revision}-{name}.jsonl"


def _download() -> None:
    from datasets import load_dataset  # a slow import that only the download needs

    corpus = load_dataset(CORPUS_REPO, "corpus", split="corpus", revision=CORPUS_REVISION)
    queries = load_dataset(QUERIES_REPO, "queries", split="queries", revision=CORPUS_REVISION)
    qrels = load_dataset(QRELS_REPO, split="test", revision=QRELS_REVISION)

    with _cache_path("corpus").with_suffix(".tmp").open("w") as f:
        for row in corpus:
            f.write(json.dumps(row) + "\n")
    with _cache_path("queries").with_suffix(".tmp").open("w") as f:
        for row in queries:
            f.write(json.dumps(row) + "\n")
    with _cache_path("qrels").with_suffix(".tmp").open("w") as f:
        for row in qrels:
            f.write(json.dumps(row) + "\n")

    for name in ("corpus", "queries", "qrels"):
        _cache_path(name).with_suffix(".tmp").replace(_cache_path(name))


def _ensure_cached() -> None:
    if not all(_cache_path(n).exists() for n in ("corpus", "queries", "qrels")):
        _download()


def documents() -> Iterator[Document]:
    _ensure_cached()
    with _cache_path("corpus").open() as f:
        for line in f:
            row = json.loads(line)
            doc_id = row["_id"]
            yield Document(
                doc_id=doc_id,
                title=row.get("title", ""),
                text=row.get("text", ""),
                metadata=synthesize(doc_id),
            )


def queries() -> Iterator[Query]:
    """All queries. Only the test queries have relevant documents."""
    _ensure_cached()
    qrels_map = _qrels_map()
    with _cache_path("queries").open() as f:
        for line in f:
            row = json.loads(line)
            qid = row["_id"]
            yield Query(
                qid=qid,
                text=row["text"],
                gold_doc_ids=frozenset(qrels_map.get(qid, set())),
            )


def _qrels_map() -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    with _cache_path("qrels").open() as f:
        for line in f:
            row = json.loads(line)
            qid = str(row["query-id"])
            doc_id = str(row["corpus-id"])
            score = int(row.get("score", 1))
            if score > 0:
                out.setdefault(qid, set()).add(doc_id)
    return out


def test_queries() -> Iterator[Query]:
    """The queries with at least one relevant document."""
    return (q for q in queries() if q.gold_doc_ids)
