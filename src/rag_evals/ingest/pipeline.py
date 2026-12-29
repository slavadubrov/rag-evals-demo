"""Documents -> chunks -> dense and BM25 vectors -> Qdrant."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from tqdm import tqdm

from rag_evals.config import settings
from rag_evals.index.qdrant_store import QdrantStore
from rag_evals.ingest.chunking import chunk_documents
from rag_evals.types import Document


def dense_dim(model_name: str | None = None) -> int:
    """The length of the vectors of an embedding model."""
    from fastembed import TextEmbedding

    return TextEmbedding.get_embedding_size(model_name or settings.embedding_model)


def ingest(
    documents: Iterable[Document],
    *,
    store: QdrantStore,
    chunk_strategy: str = "recursive",
    target_tokens: int = 256,
    overlap_tokens: int = 32,
    batch_size: int = 64,
    embedding_model: str | None = None,
) -> int:
    """Write the chunks of all documents to an empty collection and return their number."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    from fastembed import SparseTextEmbedding, TextEmbedding

    chunks = chunk_documents(
        documents,
        strategy=chunk_strategy,
        target_tokens=target_tokens,
        overlap_tokens=overlap_tokens,
    )
    if not chunks:
        raise ValueError("Cannot index an empty corpus")
    store.ensure_collection()
    if store.count():
        raise ValueError("Ingest requires an empty collection; call store.reset() first")
    dense_model = TextEmbedding(model_name=embedding_model or settings.embedding_model)
    sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")
    n = 0
    for i in tqdm(range(0, len(chunks), batch_size), desc="ingest"):
        batch = chunks[i : i + batch_size]
        texts = [c.text for c in batch]
        dense = [list(map(float, v)) for v in dense_model.passage_embed(texts)]
        sparse = [
            (list(map(int, v.indices)), list(map(float, v.values)))
            for v in sparse_model.passage_embed(texts)
        ]
        n += store.upsert(batch, dense, sparse, batch_size=batch_size)
    return n


def _info_path() -> Path:
    return settings.cache_dir / f"index-{settings.qdrant_collection}.json"


def build_index(documents: Iterable[Document]) -> int:
    """Build the main index again from the start and return the number of chunks.

    The info file is removed first and written last. An index without it is incomplete.
    """
    info = _info_path()
    info.unlink(missing_ok=True)
    dim = dense_dim()
    with QdrantStore(dense_dim=dim) as store:
        store.reset()
        n = ingest(documents, store=store)
    info.parent.mkdir(parents=True, exist_ok=True)
    info.write_text(
        json.dumps({"embedding_model": settings.embedding_model, "dense_dim": dim, "chunks": n})
    )
    return n


def open_index() -> QdrantStore:
    """Open the main index. Raises ValueError if it is missing, incomplete or outdated."""
    path = _info_path()
    if not path.exists():
        raise ValueError("There is no complete index. Run `make index` first.")
    info = json.loads(path.read_text())
    if info["embedding_model"] != settings.embedding_model:
        raise ValueError(
            f"The index was built with {info['embedding_model']}, but EMBEDDING_MODEL is "
            f"{settings.embedding_model}. Run `make index` again."
        )
    store = QdrantStore(dense_dim=info["dense_dim"])
    found = store.count() if store.client.collection_exists(store.collection) else 0
    if found != info["chunks"]:
        store.close()
        raise ValueError(
            f"The index has {found} of {info['chunks']} chunks. Run `make index` again."
        )
    return store
