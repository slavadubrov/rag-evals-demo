SHELL := /bin/bash
.DEFAULT_GOAL := help

UV ?= uv

define banner
	@printf "\n\033[1;34m▶ %s\033[0m\n" "$(1)"
endef

.PHONY: help install index golden eval eval-fast benchmark nb test lint fmt clean

help:  ## Show this help.
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)


install:  ## uv sync (creates .venv, installs all extras)
	$(call banner,uv sync)
	$(UV) sync --all-extras

index:  ## Ingest scifact into the embedded Qdrant store
	$(call banner,Seeding Qdrant index)
	$(UV) run python -m rag_evals.scripts.seed_index

golden:  ## Rebuild golden sets from scifact qrels
	$(call banner,Building golden sets)
	$(UV) run python -m rag_evals.data.golden

eval:  ## Run full eval suite, write report.md, fail on regressions
	$(call banner,Eval suite)
	$(UV) run python -m rag_evals.evaluation.runner --suite all --report report.md

eval-fast:  ## 50-query smoke subset for CI
	$(call banner,Eval smoke)
	$(UV) run python -m rag_evals.evaluation.runner --suite all --limit 50 --report report.md

benchmark:  ## Sweep chunking × embedding (no API calls), write report/benchmark.{md,json}
	$(call banner,Benchmark sweep)
	$(UV) run python -m rag_evals.scripts.benchmark

nb:  ## Execute all notebooks (uses MockBackend)
	$(call banner,Notebook execution)
	RAG_EVALS_BACKEND=mock $(UV) run python -m jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

test:  ## pytest
	$(call banner,Tests)
	$(UV) run python -m pytest

lint:  ## ruff + mypy
	$(call banner,Lint)
	$(UV) run python -m ruff check .
	$(UV) run --locked --extra dev python -m mypy src

fmt:  ## ruff format
	$(call banner,Format)
	$(UV) run python -m ruff format .

clean:  ## Remove caches, artefacts, and the embedded Qdrant store
	$(call banner,Clean)
	rm -rf .venv .pytest_cache .mypy_cache .ruff_cache report.md report.json report data/cache qdrant_storage qdrant_bench __pycache__
	find . -type d -name __pycache__ -exec rm -rf {} +

.PHONY: setup format types scan check

setup:
	uv sync --locked

format:
	uv run --locked ruff check --fix .
	uv run --locked ruff format .

types:
	uv run --locked --extra notebooks pyrefly check

scan:
	SKYLOS_NO_TELEMETRY=1 uv run --locked skylos . --exclude .skylos/cache -a --gate --no-upload --no-clipboard --format concise

check: lint types scan test
