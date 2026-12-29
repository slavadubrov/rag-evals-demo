.DEFAULT_GOAL := help
.PHONY: help setup offline index golden eval eval-fast compare live benchmark nb \
	format lint types scan test check clean

RUNNER := uv run python -m rag_evals.evaluation.runner
NB ?= notebooks/*.ipynb

help: ## List the targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-z0-9_-]+:.*## / {printf "  %-10s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Install the locked packages
	uv sync --locked

# ---- Answers ------------------------------------------------------------------

offline: ## Score five stored answers: no key, no download
	$(RUNNER) --suite offline

live: ## Let OpenAI answer and judge five questions: needs a key, about 41 calls
	$(RUNNER) --suite generation --live

# ---- Search on SciFact --------------------------------------------------------

index: ## Download SciFact and a small model (80 MB) and build the index
	uv run python -m rag_evals.scripts.seed_index

eval: ## Score search, filters and the stored answers
	$(RUNNER) --suite all --report report/eval.md

eval-fast: ## The same with 50 queries
	$(RUNNER) --suite all --limit 50 --report report/eval.md

compare: ## Compare dense, BM25 and hybrid search
	uv run python -m rag_evals.scripts.compare_search

benchmark: ## Compare chunk settings and embedding models (300 MB of models)
	uv run python -m rag_evals.scripts.benchmark

golden: ## Write the query files again, without the index
	uv run python -m rag_evals.data.golden

nb: ## Run notebooks, results in report/notebooks: make nb NB=notebooks/05*.ipynb
	uv run --extra notebooks jupyter nbconvert --to notebook --execute --output-dir report/notebooks $(NB)

# ---- Checks -------------------------------------------------------------------

format: ## Sort imports, apply safe fixes, format
	uv run --locked ruff check --fix .
	uv run --locked ruff format .

lint: ## Ruff
	uv run --locked ruff check .
	uv run --locked ruff format --check .

types: ## Pyrefly
	uv run --locked pyrefly check

scan: ## Skylos: secrets, security findings, vulnerable dependencies
	SKYLOS_NO_TELEMETRY=1 uv run --locked skylos . -a --gate --no-upload --no-clipboard --format concise

test: ## Unit tests: no key, no network
	uv run --locked pytest -q

check: lint types scan test ## Everything above; run it before a commit

clean: ## Delete reports and tool caches; the index and SciFact stay
	rm -rf report .pytest_cache .ruff_cache
