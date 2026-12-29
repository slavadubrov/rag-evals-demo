# The data

## SciFact

`make index` downloads the [BEIR](https://arxiv.org/abs/2104.08663) version of SciFact from Hugging
Face to `data/cache/`: 5,183 abstracts and 300 test queries with their relevant documents. A query is a
scientific claim, and a relevant document supports or refutes it. The revision is fixed in
[`scifact.py`](../src/rag_evals/data/scifact.py).

SciFact has no metadata. [`metadata.py`](../src/rag_evals/data/metadata.py) invents a `tenant`, a
`locale` and a `domain` for each document from a hash of its id, so that there is something to filter.
The values are the same on each computer and have nothing to do with the text.

`make index` also writes two query files to `data/golden/`. `make golden` writes them again.

| File | Content |
| --- | --- |
| `retrieval.jsonl` | The query and the ids of its relevant documents |
| `filter_aware.jsonl` | The same with an access filter (`tenant`) and a search filter (`locale` or `domain`). The search filter is wrong for 94 of the 300 queries. The access filter is always right. |

Both folders are not in Git.

## Test questions

`data/fixtures/generation.jsonl` has eight invented questions. The commands score the five with the
split `heldout`. The three with the split `calibration` are free for trying out prompts. One question
is one line; here it is spread over several:

```json
{
  "qid": "test-1",
  "split": "heldout",
  "query": "How long are Orion audit logs retained?",
  "context": [
    {"doc_id": "logs", "text": "Orion retains audit logs for 90 days."},
    {"doc_id": "other", "text": "Nova retains audit logs for 14 days."}
  ],
  "reference_answers": ["90 days"],
  "nuggets": [["90 days"]],
  "answerable": true,
  "fixture_answer": "90 days [logs].",
  "gold_doc_ids": ["logs"]
}
```

| Field | Meaning |
| --- | --- |
| `context` | The passages that the model gets |
| `reference_answers` | Accepted answers. Empty if the passages do not have the answer |
| `nuggets` | The expected facts. Each one is a list of accepted wordings, such as `["no", "does not"]` |
| `answerable` | `false` if the right reply is “I don't know.” |
| `fixture_answer` | The stored answer that `make offline` scores |
| `gold_doc_ids` | The passages that the answer has to cite |

`data/fixtures/calibration.jsonl` has the six claims that test the judge before a live run.

To add a question, add a line with a new `qid` and the split `heldout`, and run `make offline`. The
command names the first mistake in the labels.

## Your own documents

[`scifact.py`](../src/rag_evals/data/scifact.py) has two functions that the other modules use. Let
them return your data:

```python
def documents() -> Iterator[Document]:
    for path in Path("my_docs").glob("*.md"):
        yield Document(path.stem, path.stem, path.read_text(), metadata=synthesize(path.stem))


def test_queries() -> Iterator[Query]:
    yield Query("q1", "How long can I send something back?", frozenset({"refunds"}))
```

A `Document` has an id, a title, the text and the metadata. A `Query` has an id, the text and the ids
of its relevant documents. Then run `make index`, `make compare` and `make eval`.

`synthesize()` invents the metadata. If your documents have their own, pass it instead, and change
`build_filter_aware()` in [`golden.py`](../src/rag_evals/data/golden.py) so that it writes the filters
that your system uses.
