# How it works

## Two suites that do not touch each other

The search suite runs on SciFact. The answer suite runs on
[`data/fixtures/generation.jsonl`](../data/fixtures/generation.jsonl), where each question has its own
passages. A bad search therefore cannot lower the score of an answer, and a bad answer cannot hide in
the search scores. The price is that no score covers both.

[`evaluation/runner.py`](../src/rag_evals/evaluation/runner.py) runs the suites. Its option `--suite`
takes `all`, `retrieval`, `filter`, `generation` or `offline`. `rag-evals eval` is the same command.

## From documents to the index

`make index` runs [`ingest/pipeline.py`](../src/rag_evals/ingest/pipeline.py):

1. Each abstract gets its title in front and is cut into chunks of at most 1,024 characters, which is
   about 256 tokens. A cut goes to the end of a paragraph, line, sentence or word. The next chunk
   repeats the last 128 characters. SciFact becomes 11,036 chunks.
2. Each chunk gets a dense vector from `bge-small-en-v1.5` with 384 numbers, and a BM25 vector.
3. Both go to a local Qdrant folder, `qdrant_storage/`. There is no server. Only one process can open
   the folder; set `QDRANT_URL` to use a server.

`make index` always starts again from an empty index. It writes a small file with the number of chunks
and the embedding model at the end. If the file is missing or does not fit, `make eval` asks you to run
`make index` again and does not score half an index.

## One query

Dense and BM25 search return 50 chunks each.
[`hybrid_rrf.py`](../src/rag_evals/retrieval/hybrid_rrf.py) keeps the best chunk of each document and
adds 1 / (60 + place) for each list that has the document. The first ten documents count for Recall@10
and nDCG@10.

## One answer

`make live` sends the question and its passages to `gpt-5.6-luna`. The reply has a fixed format:
observations, the answer, the cited ids and whether the model refuses. The code rejects a reply that
cites an unknown passage or whose text and list of citations differ. Then the six checks and the judge
score the answer. An answer that fails is counted as failed, and the run goes on.

[`generation/llm.py`](../src/rag_evals/generation/llm.py) is the only module that calls OpenAI. It does
not repeat a failed call, and a failed call never falls back to a stored answer. `.env` sets the models
and the limits: 60 seconds and 4,096 tokens for each call, 200 calls for each model object.

## Reports and exit codes

A JSON report has every query or answer with its scores, the counts of missing and invalid ones, and
what you need to compare two runs: hashes of the data, the code and `uv.lock`, the model names and the
tokens of each call.

| Exit code | Meaning |
| --- | --- |
| 0 | All limits hold. |
| 1 | A query has no result, an answer failed, a judgment is invalid, or, with `--quality-gates`, a score is below its limit. |
| 2 | The run did not start, for example without an index or a key. The command prints one line. |

## Other commands

```bash
# Can this key call these models? One small request each.
uv run python -m rag_evals.scripts.probe_models gpt-5.6-luna gpt-5.6-terra

# Let both models answer the five questions, and let a judge compare the answers in both orders. Paid.
uv run python -m rag_evals.scripts.benchmark --skip-chunking --skip-embedding --live

# Another model as the judge. Paid.
uv run python -m rag_evals.evaluation.runner --suite generation --live --judge-model gpt-5.6-terra
```
