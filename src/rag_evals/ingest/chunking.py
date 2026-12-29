"""Cut documents into chunks: by size, or at headings."""

from __future__ import annotations

import re
from collections.abc import Iterable
from itertools import pairwise

from rag_evals.types import Chunk, Document

CHARS_PER_TOKEN = 4  # an estimate; use a tokenizer if the model has a hard limit


def _split_position(text: str, lower: int, end: int, separators: tuple[str, ...]) -> int:
    """The end of the last separator between ``lower`` and ``end``, else ``end``."""
    for sep in separators:
        cut = text.rfind(sep, lower, end)
        if cut >= 0:
            return cut + len(sep)
    return end


def recursive_split(
    text: str,
    *,
    target_tokens: int = 256,
    overlap_tokens: int = 32,
    separators: tuple[str, ...] = ("\n\n", "\n", ". ", " "),
) -> list[str]:
    """Cut the text into pieces of at most ``target_tokens``, each overlapping the one before.

    A cut goes to the last paragraph end in the second half of the piece. If there is none, it
    goes to the last line end, sentence end or space.
    """
    if not 0 <= overlap_tokens < target_tokens:
        raise ValueError("Require target_tokens > 0 and 0 <= overlap_tokens < target_tokens")
    if any(not sep for sep in separators):
        raise ValueError("Separators must be nonempty")
    target_chars = target_tokens * CHARS_PER_TOKEN
    overlap_chars = overlap_tokens * CHARS_PER_TOKEN
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + target_chars, len(text))
        if end < len(text):
            lower = start + max(overlap_chars + 1, target_chars // 2)
            end = _split_position(text, lower, end, separators)
        if piece := text[start:end].strip():
            chunks.append(piece)
        if end == len(text):
            break
        start = end - overlap_chars
    return chunks


_HEADING_RE = re.compile(r"(?m)^(#{1,6}\s+.+|[A-Z][A-Z0-9 \-]{4,}$)")


def structural_split(text: str, target_tokens: int = 256) -> list[str]:
    """Cut at Markdown headings and at lines in capitals. Cut a longer section by size."""
    if target_tokens <= 0:
        raise ValueError("target_tokens must be positive")
    boundaries = sorted({0, *(m.start() for m in _HEADING_RE.finditer(text)), len(text)})
    out: list[str] = []
    for start, end in pairwise(boundaries):
        section = text[start:end].strip()
        if len(section) > target_tokens * CHARS_PER_TOKEN:
            out.extend(recursive_split(section, target_tokens=target_tokens, overlap_tokens=0))
        elif section:
            out.append(section)
    return out


def chunk_documents(
    docs: Iterable[Document],
    *,
    strategy: str = "recursive",
    target_tokens: int = 256,
    overlap_tokens: int = 32,
) -> list[Chunk]:
    """Chunk each document with its title in front of the text."""
    if strategy not in {"recursive", "structural"}:
        raise ValueError(f"Unknown chunk strategy: {strategy}")
    out: list[Chunk] = []
    for doc in docs:
        text = (doc.title + "\n\n" + doc.text).strip() if doc.title else doc.text
        if strategy == "recursive":
            pieces = recursive_split(
                text, target_tokens=target_tokens, overlap_tokens=overlap_tokens
            )
        else:
            pieces = structural_split(text, target_tokens=target_tokens)
        for i, piece in enumerate(pieces):
            out.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}::{i}",
                    doc_id=doc.doc_id,
                    text=piece,
                    position=i,
                    metadata=doc.metadata,
                )
            )
    return out
