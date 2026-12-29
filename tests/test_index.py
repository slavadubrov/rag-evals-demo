"""The evaluation must not run on an index that is missing, incomplete or outdated."""

import pytest

from rag_evals.config import settings
from rag_evals.ingest import pipeline
from rag_evals.ingest.pipeline import build_index, open_index


def test_build_and_open(word_models, small_corpus):
    assert build_index(small_corpus) == 4
    with open_index() as store:
        assert store.count() == 4
        assert store.survivor_ids({}) == {"d1", "d2", "d3", "d4"}


def test_building_again_replaces_the_old_index(word_models, small_corpus):
    build_index(small_corpus)
    assert build_index(small_corpus[:1]) == 1
    with open_index() as store:
        assert store.survivor_ids({}) == {"d1"}


def test_no_index_leaves_no_empty_folder(folders):
    with pytest.raises(ValueError, match="make index"):
        open_index()
    assert not settings.qdrant_path.exists()


def test_an_interrupted_build_is_not_accepted(word_models, small_corpus, monkeypatch):
    def interrupted(documents, *, store):
        pipeline_ingest(documents[:2], store=store)
        raise KeyboardInterrupt

    build_index(small_corpus)
    pipeline_ingest = pipeline.ingest
    monkeypatch.setattr(pipeline, "ingest", interrupted)
    with pytest.raises(KeyboardInterrupt):
        build_index(small_corpus)
    with pytest.raises(ValueError, match="no complete index"):
        open_index()


def test_missing_chunks_are_noticed(word_models, small_corpus, monkeypatch, tmp_path):
    build_index(small_corpus)
    monkeypatch.setattr(settings, "qdrant_path", tmp_path / "another folder")
    with pytest.raises(ValueError, match="0 of 4 chunks"):
        open_index()


def test_another_embedding_model_is_noticed(word_models, small_corpus, monkeypatch):
    build_index(small_corpus)
    monkeypatch.setattr(settings, "embedding_model", "another-model")
    with pytest.raises(ValueError, match="EMBEDDING_MODEL is another-model"):
        open_index()
