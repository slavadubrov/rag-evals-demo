# The scores

Each table has the name in the Markdown report, the key in the JSON report and the question that the
score answers.

## Search

[`evaluation/retrieval.py`](../src/rag_evals/evaluation/retrieval.py), on SciFact: `make eval`

| Score | Key | Question |
| --- | --- | --- |
| Recall@k | `recall_at_k` | Which share of the relevant documents is in the first k results? |
| Precision@k | `precision_at_k` | Which share of the first k results is relevant? |
| Hit@k | `hit_rate_at_k` | Is at least one relevant document in the first k results? |
| nDCG@k | `ndcg_at_k` | Are the relevant documents near the top? A document counts 1 / log2(place + 1), and the sum is divided by the best possible sum. |
| MRR | `mrr` | 1 / place of the first relevant document |
| MAP | `map` | The precision at the place of each relevant document, averaged |
| Coverage | `coverage` | Which share of all relevant documents appears in the results of any query? |

- The scores count documents. Two chunks of one document count once, at the better place.
- A query without a result scores zero. The report counts these queries in `n_missing`.
- MRR, MAP and coverage look at three times as many results as k: 30 for k = 10.
- A SciFact query has 1.13 relevant documents on average. That limits Precision@10 to 0.113, so the
  measured 0.095 is not low.
- Recall and MRR come with a 95% interval from 1,000 random samples of the same queries.
- The tests check the example of the article, which you can calculate by hand: Recall@5 = 0.750,
  MRR = 0.625, nDCG@5 = 0.627.

## Filters

[`evaluation/filter_exclusion.py`](../src/rag_evals/evaluation/filter_exclusion.py): `make eval`

A metadata filter runs before the search. The **false-exclusion rate** is the share of queries whose
relevant documents were all removed by the filter. No ranking can bring them back.

An access filter such as `tenant` is different from a search filter such as `locale`. A document that
the caller may not see is no loss, so it does not count as relevant. The search filter must not change
the access filter; the code raises an error if both use the same field.

- `rate_against_survivors(queries, survivors_for)` computes the rate. `survivors_for` returns the ids
  of the documents that pass a filter. With the index, this is `QdrantStore.survivor_ids`.
- `predicate_precision_recall()` compares the filters that a model wrote with the right ones, field
  by field.
- Recall@k falls too when a filter is wrong, but it does not name the cause. Do not take the relevant
  documents from the filtered list: the queries that lost their document disappear from the mean, and
  the recall looks good. Notebook 04 shows both numbers.
- With `--quality-gates`, the limit of 2% applies to the queries with a right filter. With the test
  data, this can fail only if the index is incomplete. The limit makes sense for your own filters.

## Answers, checked by code

[`evaluation/answer.py`](../src/rag_evals/evaluation/answer.py): `make offline` and `make live`

| Check | Key | Question |
| --- | --- | --- |
| Exact match | `exact_match` | Is the answer equal to a reference answer? Case, punctuation and citations do not count. |
| Word overlap | `token_f1` | How many words do the answer and the reference share? |
| Expected fact | `nugget_lexical_coverage` | Which share of the expected facts is in the answer, word for word? |
| Refusal | `abstention_correct` | Does the answer say “I don't know” exactly when the passages do not have the answer? |
| Source exists | `citation_id_validity` | Which share of the cited ids belongs to a passage? |
| Right source | `citation_gold_recall` | Which share of the right passages is cited? |

A check that does not apply has no score. An answer without a citation has no score for “source
exists”, and a question without an answer has no score for “exact match”.

## Answers, scored by a judge

`make live`. One answer with one claim costs eight calls, and each further claim costs two.

| Score | Key | Question | Code |
| --- | --- | --- | --- |
| Faithfulness | `faithfulness` | Which share of the claims do the passages support? | [`faithfulness.py`](../src/rag_evals/evaluation/faithfulness.py) |
| Citation support | `citation_set_support` | The same, with only the cited passages | [`context.py`](../src/rag_evals/evaluation/context.py) |
| Expected fact, by meaning | `nugget_semantic_coverage` | Which expected facts does the answer state, in any words? | `context.py` |
| Expected fact in the passages | `context_nugget_recall` | Which expected facts do the passages have? A low score means that the search failed. | `context.py` |
| Relevance, 1 to 5 | `relevance` | Does the answer fit the question? | [`llm_judge.py`](../src/rag_evals/evaluation/llm_judge.py) |
| Correctness, 1 to 5 | `correctness` | Does it agree with the reference and the passages? | `llm_judge.py` |

- Each score has a status: `ok`, `invalid` or `not_applicable`. An invalid score is empty, not zero,
  and the command ends with exit code 1. “I don't know.” has no claims, so faithfulness does not
  apply.
- A quote from the passages does not prove that the verdict is right. Compare the judge with labels
  from people before you rely on it.
- The judge writes its evidence before the verdict, because a model writes the fields of a schema in
  their order. This is called schema-guided reasoning (SGR). The schemas are in
  [`schemas.py`](../src/rag_evals/evaluation/schemas.py). OpenAI guarantees the
  [format](https://developers.openai.com/api/docs/guides/structured-outputs), not the content.
- `faithfulness(answer, context, use_heuristic=True)` compares only words and needs no model. It does
  not see a “not”.

## Functions without a command

| Function | What it does |
| --- | --- |
| `llm_judge.averaged_pairwise()` | Lets a judge compare two answers in both orders. If the orders disagree, the result is a tie. |
| `llm_judge.measure_position_bias()` | How often does the judge choose the first answer? 0 is fair, 0.5 means always. |
| `lost_in_middle.position_stratified_eval()` | Puts the right passage first, in the middle and last, and asks the same question each time. |
| `reranking.compare_rerankers()` | Scores several rerankers on the same results. The search runs once for each query. |
| `latency.Tracer` | Measures stages and returns p50, p95 and p99. |

Notebooks 03, 06 and 07 use the first three. Use many questions for each of them: one question for
each position or judge does not show a difference between models. The position test goes back to
[Lost in the Middle](https://arxiv.org/abs/2307.03172).
