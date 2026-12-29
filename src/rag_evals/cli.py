"""The command ``rag-evals``: ``seed`` builds the index, ``eval`` runs the suites."""

from __future__ import annotations

import typer

from rag_evals.evaluation import runner
from rag_evals.scripts import seed_index

app = typer.Typer(help="Evaluate a RAG system: search, filters and answers.", add_completion=False)
app.command("eval")(runner.main)


@app.command()
def seed() -> None:
    """Download SciFact and build the search index."""
    seed_index.main()


if __name__ == "__main__":
    app()
