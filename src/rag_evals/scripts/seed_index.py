"""Download SciFact, build the search index and write the query files."""

from __future__ import annotations

from rag_evals.data import golden, scifact
from rag_evals.ingest.pipeline import build_index


def main() -> None:
    print(f"Indexed {build_index(scifact.documents()):,} chunks")
    golden.main()


if __name__ == "__main__":
    main()
