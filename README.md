# rag-evals-demo

Score each part of a RAG system on its own: the search, the metadata filter and the answer.

A wrong answer can come from the search, from a filter or from the model. This repository computes
the scores that tell these cases apart, in plain Python that you can read and copy. It is the code
for the article
[RAG Evaluation Metrics: Retrieval, Reranking, Generation](https://slavadubrov.com/blog/2026/05/10/rag-evaluation-metrics/).
The search runs on SciFact, 5,183 scientific abstracts with 300 labeled queries. The answer checks
run on five short questions that come with the repository.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/six-checks.dark.svg">
  <img alt="Six checks in code find three wrong answers: 14 days from another product, a source that does not exist, and a refusal. They miss a “not”: a correct sentence and its opposite pass the same checks." src="docs/diagrams/six-checks.svg" width="840">
</picture>

## Score answers without a key

You need [uv](https://docs.astral.sh/uv/) and Make. The packages take 570 MB on disk. This part
needs no API key and calls no model.

```bash
git clone https://github.com/slavadubrov/rag-evals-demo
cd rag-evals-demo
make setup
make offline
```

`make offline` scores the answers stored in
[`data/fixtures/generation.jsonl`](data/fixtures/generation.jsonl). They are right, so each check
prints 1.000. Now make one wrong: in the line `test-1`, replace `90 days [logs].` with
`14 days [other].` and run the command again. Four scores fall:

```text
| check         | mean  | answers scored | invalid |
| ------------- | ----- | -------------- | ------- |
| Exact match   | 0.667 | 3              | 0       |
| Word overlap  | 0.833 | 3              | 0       |
| Expected fact | 0.667 | 3              | 0       |
| Refusal       | 1.000 | 5              | 0       |
| Source exists | 1.000 | 3              | 0       |
| Right source  | 0.667 | 3              | 0       |
```

For the other two questions the right answer is “I don't know.” Only the refusal check scores them.

## Commands

| Command | Needs | What you get |
| --- | --- | --- |
| `make offline` | nothing | Six checks on the stored answers |
| `make live` | an OpenAI key, less than $0.30 | New answers, the same checks and six scores from a judge |
| `make index` | 80 MB of downloads, 3 minutes | The SciFact index for the next two commands |
| `make eval` | the index, 1 minute | Scores and latency of hybrid search, and the filter score |
| `make compare` | the index, 90 seconds | Dense, BM25 and hybrid search side by side |
| `make benchmark` | 300 MB for two more models | Four chunk settings and three embedding models on 800 documents |

The times are from an Apple M5 Max without a GPU. `make eval-fast` scores 50 queries in 15 seconds.
Each command writes a Markdown and a JSON report to `report/`.

A command ends with exit code 1 if a query gets no result, an answer fails or a judgment is invalid.
With `--quality-gates` it also fails below the limits in [`.env.example`](.env.example). This run
fails, because Recall@10 on SciFact is 0.845 and the limit is 0.85:

```bash
uv run python -m rag_evals.evaluation.runner --suite retrieval --quality-gates
```

## How the judge decides

For `make live`, copy `.env.example` to `.env` and add your key. A run makes about 41 calls with at
most 4,096 output tokens each. At the prices of December 2026, that costs less than $0.30.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/one-live-question.dark.svg">
  <img alt="One question costs nine model calls: one writes the answer and eight judge it. A claim counts as supported only if the code finds the quote of the judge in the passages. Otherwise the verdict is invalid, the answer has no score and the command ends with exit code 1." src="docs/diagrams/one-live-question.svg" width="840">
</picture>

If the judge invents its evidence, the command fails and the verdict does not count in the mean. The
rule is in [`faithfulness.py`](src/rag_evals/evaluation/faithfulness.py). Before the first question,
the judge checks six claims with a known verdict, for example “Backups are included.” against the
text “Backups are not included.” The report shows how many it got right.

## Results on SciFact

| Search | Found, of 300 | Recall@10 | nDCG@10 |
| --- | --- | --- | --- |
| Dense, `bge-small-en-v1.5` | 255 | 0.836 | 0.725 |
| BM25 | 242 | 0.787 | 0.669 |
| Hybrid, both merged | 257 | 0.845 | 0.720 |

A query counts as found if a relevant document is among its first ten results. Hybrid search finds
two more than dense search. Behind this small difference, 22 queries changed:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/scifact-merge.dark.svg">
  <img alt="Merging BM25 into dense search helps 12 of 300 queries and hurts 10. A first place in one list scores 0.0164. Place 50 in both lists scores 0.0182 and comes first." src="docs/diagrams/scifact-merge.svg" width="840">
</picture>

`make compare` prints these 22 queries. In all ten lost queries, the document is not among the 50
results of BM25. The places for all 300 queries are in
[`docs/results/scifact-search.json`](docs/results/scifact-search.json). The means are close together:
the 95% interval for the recall of dense search goes from 0.79 to 0.88.

`make eval` also reports that 30% of the queries lose their document to a filter. The test data
cause this: 94 of the 300 queries have a wrong filter, so that the score has something to find.

## Use your own data

If you have search results already, you need one function and no index:

```python
from rag_evals.evaluation.retrieval import evaluate_runs

found = {"q1": ["d8", "d3", "d1"], "q2": ["d2", "d6", "d4"]}  # best result first
relevant = {"q1": ["d3"], "q2": ["d7", "d2"]}
m = evaluate_runs(found, relevant, k=3)
print(f"Recall@3 {m.recall_at_k:.2f}, MRR {m.mrr:.2f}, nDCG@3 {m.ndcg_at_k:.2f}")
# Recall@3 0.75, MRR 0.75, nDCG@3 0.62
```

[`data/README.md`](data/README.md) shows how to add your own questions and how to search your own
documents with the same commands.

## Notebooks

`make nb NB=notebooks/05*.ipynb` runs a notebook and writes the result to `report/notebooks/`. To
open all of them, use `uv run --extra notebooks jupyter lab notebooks`.

| Notebook | Shows | Run first |
| --- | --- | --- |
| 00 | What is in the index | `make index` |
| 01 | Ranking metrics, first for four queries that you can check by hand | `make index` |
| 02, 03 | Hybrid search and reranking. 03 needs `uv sync --all-extras` and a 2.3 GB model | `make index` |
| 04 | Filters that remove the right document | `make index` |
| 05, 06 | Faithfulness, and the place of the right passage, without a model | nothing |
| 07 | A judge that prefers the first of two answers, without a model | nothing |
| 08 | All results of a run | `make index` |
| 09 | Chunk settings and embedding models | `make benchmark` |

## Limits

- The five questions are invented and short. They test the scores, not a model.
- Each question brings its own passages. No score covers the full way from a query to an answer.
- The model that answers and the judge are both from OpenAI and can share errors.
- Scores on scientific abstracts do not tell you how a search works on your documents.
- The reports count tokens. They do not calculate the cost.
- Only one process can open the index. Close a notebook before you run `make eval`.

## Development

`make check` runs Ruff, Pyrefly, Skylos and the tests. The tests need no key and no network.
`make help` lists all commands. To change a notebook, edit `notebooks/_build.py` and run it.

[All scores](docs/metrics.md) · [How it works](docs/how-it-works.md) · [The data](data/README.md) ·
[MIT License](LICENSE)
