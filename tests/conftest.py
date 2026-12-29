"""No test uses the network, a real key or the index of the developer."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import fastembed
import openai
import pytest

os.environ["RAG_EVALS_BACKEND"] = "mock"

from rag_evals.config import settings
from rag_evals.data import scifact
from rag_evals.data.metadata import synthesize
from rag_evals.types import Document, Query


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """Empty folders for the index, the cache and the query files."""
    monkeypatch.setattr(settings, "qdrant_url", None)
    monkeypatch.setattr(settings, "qdrant_path", tmp_path / "qdrant")
    monkeypatch.setattr(settings, "cache_dir", tmp_path / "cache")
    monkeypatch.setattr(settings, "golden_dir", tmp_path / "golden")
    return tmp_path


def _good_reply(schema: str, question: dict[str, Any]) -> dict[str, Any]:
    """What a careful model would return for the questions in data/fixtures."""
    if schema == "GroundedAnswer":
        asked = question["question_and_context"].split("Question:")[1]
        answers = {"Orion": ("90 days", "logs"), "trial": ("No", "trial")}
        answers["formats"] = ("CSV and JSON", "exports")
        for word, (answer, doc) in answers.items():
            if word in asked:
                reply = {"abstain": False, "answer": f"{answer} [{doc}].", "cited_doc_ids": [doc]}
                return {"evidence_observations": [], **reply}
        abstention = {"abstain": True, "answer": "", "cited_doc_ids": []}
        return {"evidence_observations": [], **abstention}
    if schema == "Claims":
        return {"claims": [] if "don't know" in question["answer"] else [question["answer"]]}
    if schema == "Support":
        supported = question["claim"] == question["context"] or "[" in question["claim"]
        verdict = "SUPPORTED" if supported else "NOT_SUPPORTED"
        return {"evidence_quote": question["context"][:20], "explanation": "", "verdict": verdict}
    if schema == "NuggetCoverage":
        found = list(range(len(question["nuggets"])))
        return {"evidence_observation": "", "covered_indices": found}
    return {"evidence_observation": "", "explanation": "", "score": 5}


@pytest.fixture
def fake_openai(monkeypatch) -> SimpleNamespace:
    """Replace the OpenAI client. Tests can change ``reply`` and read ``schemas``."""
    fake = SimpleNamespace(schemas=[], reply=_good_reply)

    class Client:
        def __init__(self, **_: Any) -> None:
            self.chat = SimpleNamespace(completions=self)

        def __enter__(self):
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def create(self, **request: Any) -> SimpleNamespace:
            schema = request["response_format"]["json_schema"]["name"]
            fake.schemas.append(schema)
            content = json.dumps(fake.reply(schema, json.loads(request["messages"][-1]["content"])))
            message = SimpleNamespace(content=content, refusal=None)
            choice = SimpleNamespace(finish_reason="stop", message=message)
            return SimpleNamespace(model=request["model"], usage=None, choices=[choice])

    monkeypatch.setattr(openai, "OpenAI", Client)
    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-real-key")
    return fake


class _WordModel:
    """Stands in for both FastEmbed models: one dimension for each of four words."""

    WORDS = ("moon", "sun", "river", "stone")

    def __init__(self, model_name: str) -> None:
        self.sparse = "bm25" in model_name

    @classmethod
    def get_embedding_size(cls, model_name: str) -> int:
        return len(cls.WORDS)

    @classmethod
    def list_supported_models(cls) -> list[str]:  # the Qdrant client looks at this list
        return list(cls.WORDS)

    def _vector(self, text: str) -> Any:
        counts = [float(text.lower().count(word)) for word in self.WORDS]
        if not self.sparse:
            return [count + 0.01 for count in counts]
        found = {i: count for i, count in enumerate(counts) if count}
        return SimpleNamespace(indices=list(found), values=list(found.values()))

    def passage_embed(self, texts: list[str]) -> list[Any]:
        return [self._vector(text) for text in texts]

    def query_embed(self, query: str) -> Iterator[Any]:
        return iter([self._vector(query)])


@pytest.fixture
def word_models(monkeypatch):
    monkeypatch.setattr(fastembed, "TextEmbedding", _WordModel)
    monkeypatch.setattr(fastembed, "SparseTextEmbedding", _WordModel)


@pytest.fixture
def small_corpus(folders, monkeypatch) -> list[Document]:
    """Four documents and three queries in place of SciFact."""
    texts = {
        "d1": "The moon has no air.",
        "d2": "The sun is hot.",
        "d3": "A river carries stone.",
        "d4": "Stone is hard.",
    }
    documents = [Document(d, "", text, synthesize(d)) for d, text in texts.items()]
    queries = [
        Query("q1", "Is there air on the moon?", frozenset({"d1"})),
        Query("q2", "Is the sun hot?", frozenset({"d2"})),
        Query("q3", "What does a river carry?", frozenset({"d3", "d4"})),
    ]
    monkeypatch.setattr(scifact, "documents", lambda: iter(documents))
    monkeypatch.setattr(scifact, "test_queries", lambda: iter(queries))
    return documents
