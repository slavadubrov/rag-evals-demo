"""Names and size of the two vectors in the collection.

The payload of a point has doc_id, chunk_id, text, tenant, locale and domain.
"""

from __future__ import annotations

DENSE_VECTOR_NAME = "dense"  # cosine similarity
SPARSE_VECTOR_NAME = "sparse"  # Qdrant/bm25; the collection computes the IDF part
DENSE_DIM = 384  # bge-small-en-v1.5
