"""Write the notebooks. Edit this file, not the .ipynb files, and run it again.

The metrics are in src/rag_evals/. The notebooks only call them.
"""

from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent

FOLDER = Path(__file__).resolve().parent


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "source": _lines(text),
        "outputs": [],
        "execution_count": None,
    }


def _lines(text: str) -> list[str]:
    return dedent(text).strip().splitlines(keepends=True)


def notebook(cells: list[dict]) -> str:
    for number, cell in enumerate(cells):
        cell["id"] = f"cell-{number}"
    return json.dumps(
        {
            "cells": cells,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        },
        indent=1,
        ensure_ascii=False,
    )


# The first cell of every notebook that searches: 50 queries and an open index.
OPEN_INDEX = """
import json

from rag_evals.config import settings
from rag_evals.ingest.pipeline import open_index

store = open_index()  # one process can open the index, so close it at the end
queries = (settings.golden_dir / "retrieval.jsonl").read_text().splitlines()
rows = [json.loads(line) for line in queries[:50]]
gold = {row["qid"]: row["gold_doc_ids"] for row in rows}
"""

NOTEBOOKS = {
    "00_setup_and_index": [
        md(
            """
            # 00: What is in the index

            Run `make index` in a terminal first. It downloads SciFact and an embedding model
            (about 80 MB) and writes the index and the query files.
            """
        ),
        code(
            """
            from rag_evals.data import scifact
            from rag_evals.ingest.pipeline import open_index

            store = open_index()
            print(f"{len(list(scifact.documents())):,} documents, {store.count():,} chunks")
            """
        ),
        md(
            """
            SciFact has no metadata. The project invents a tenant, a locale and a domain for each
            document, so that notebook 04 has something to filter.
            """
        ),
        code(
            """
            from collections import Counter

            for field in ("tenant", "locale", "domain"):
                print(field, dict(Counter(d.metadata[field] for d in scifact.documents())))
            """
        ),
        md("One query with its relevant documents, and one of these documents:"),
        code(
            """
            query = next(scifact.test_queries())
            print(query.text, sorted(query.gold_doc_ids))
            document = next(d for d in scifact.documents() if d.doc_id in query.gold_doc_ids)
            print(document.title, document.text[:300], sep="\\n")
            store.close()
            """
        ),
    ],
    "01_retrieval_metrics": [
        md(
            """
            # 01: Ranking metrics

            First the four queries of the article, whose scores you can check by hand. Then the
            same metrics for dense search on 50 SciFact queries.
            """
        ),
        code(
            """
            from rag_evals.evaluation.retrieval import evaluate_runs

            example_gold = {"q1": {"d3"}, "q2": {"d7", "d2"}, "q3": {"d11"}, "q4": {"d5"}}
            example_runs = {
                "q1": ["d8", "d3", "d1", "d4", "d2", "d9", "d6", "d10", "d12", "d13"],
                "q2": ["d2", "d6", "d4", "d7", "d1", "d3", "d8", "d11", "d5", "d9"],
                "q3": ["d11", "d2", "d3", "d4", "d1", "d6", "d7", "d8", "d10", "d12"],
                "q4": ["d1", "d2", "d3", "d6", "d8", "d9", "d10", "d12", "d13", "d14"],
            }
            m = evaluate_runs(example_runs, example_gold, k=5)
            print(f"Recall@5 = {m.recall_at_k:.3f}  (article: 0.750)")
            print(f"MRR      = {m.mrr:.3f}  (article: 0.625)")
            print(f"nDCG@5   = {m.ndcg_at_k:.3f}  (article: 0.627)")
            """
        ),
        code(OPEN_INDEX),
        code(
            """
            from rag_evals.evaluation.retrieval import run_queries
            from rag_evals.retrieval.dense import DenseRetriever

            search = run_queries(rows, DenseRetriever(store=store), limit=30)
            m = evaluate_runs(search.runs, gold, k=10)
            print(f"dense: Recall@10={m.recall_at_k:.3f} MRR={m.mrr:.3f} nDCG@10={m.ndcg_at_k:.3f}")
            store.close()
            """
        ),
    ],
    "02_hybrid_and_rrf": [
        md(
            """
            # 02: Hybrid search and RRF

            Reciprocal rank fusion (RRF) merges two ranked lists. It uses only the places: a
            document gets 1 / (60 + place) from each list that contains it. This is the example
            of the article, with d3, d2 and d1 at the top.
            """
        ),
        code(
            """
            from rag_evals.retrieval.hybrid_rrf import reciprocal_rank_fusion

            dense = ["d3", "d7", "d1", "d4", "d2", "d9", "d10"]
            sparse = ["d2", "d3", "d8", "d1", "d11", "d4", "d6"]
            for doc, score in reciprocal_rank_fusion([dense, sparse], k=60)[:5]:
                print(f"{doc:>4}  {score:.5f}")
            """
        ),
        md("Now dense, BM25 and hybrid search on the same 50 queries."),
        code(OPEN_INDEX),
        code(
            """
            from rag_evals.evaluation.retrieval import evaluate_runs, run_queries
            from rag_evals.retrieval.dense import DenseRetriever
            from rag_evals.retrieval.hybrid_rrf import HybridRetriever
            from rag_evals.retrieval.sparse import SparseRetriever

            dense, bm25 = DenseRetriever(store=store), SparseRetriever(store=store)
            searches = {"dense": dense, "bm25": bm25, "hybrid": HybridRetriever(dense, bm25)}
            for name, retrieve in searches.items():
                m = evaluate_runs(run_queries(rows, retrieve, limit=30).runs, gold, k=10)
                print(
                    f"{name:>6}: Recall@10={m.recall_at_k:.3f} "
                    f"MRR={m.mrr:.3f} nDCG@10={m.ndcg_at_k:.3f}"
                )
            store.close()
            """
        ),
        md(
            """
            Compare the merged list with each single list. On all 300 queries (`make compare`)
            the merge brings a relevant document into the first ten for 12 queries that dense
            search misses, and pushes it out for 10 others.
            """
        ),
    ],
    "03_reranking": [
        md(
            """
            # 03: Reranking

            A cross-encoder reads the query and one result together and sorts the results again.
            It gets the same 30 results that hybrid search returns, so it can change the order
            but not find new documents.

            This notebook needs `uv sync --all-extras` and downloads `bge-reranker-v2-m3`
            (2.3 GB). It uses 20 queries, because the model is slow without a GPU.
            """
        ),
        code(OPEN_INDEX),
        code(
            """
            from rag_evals.evaluation.retrieval import evaluate_runs, run_queries
            from rag_evals.retrieval.dense import DenseRetriever
            from rag_evals.retrieval.hybrid_rrf import HybridRetriever
            from rag_evals.retrieval.reranker import CrossEncoderReranker
            from rag_evals.retrieval.sparse import SparseRetriever

            rows = rows[:20]
            gold = {row["qid"]: row["gold_doc_ids"] for row in rows}
            hybrid = HybridRetriever(DenseRetriever(store=store), SparseRetriever(store=store))
            rerank = CrossEncoderReranker()

            def reranked(query, *, limit):
                return rerank(query, hybrid(query, limit=limit))

            for name, retrieve in {"hybrid": hybrid, "reranked": reranked}.items():
                runs = run_queries(rows, retrieve, limit=30).runs
                first = evaluate_runs(runs, gold, k=1).precision_at_k
                ndcg = evaluate_runs(runs, gold, k=10).ndcg_at_k
                print(f"{name:>8}: Precision@1={first:.3f} nDCG@10={ndcg:.3f}")
            store.close()
            """
        ),
    ],
    "04_filter_false_exclusion": [
        md(
            """
            # 04: Filters that remove the right document

            A metadata filter runs before the search. If it is wrong, the right document is gone
            and no ranking can bring it back. The false-exclusion rate is the share of queries
            whose relevant documents were all removed.

            First the example of the article. The caller belongs to the tenant acme. That is an
            access filter: a document of another tenant is no loss. The filter on `locale` only
            guesses what the caller wants.
            """
        ),
        code(
            """
            from rag_evals.evaluation.filter_exclusion import rate_against_survivors

            docs = {  # id: (tenant, locale)
                "d1": ("acme", "en-US"), "d2": ("acme", "en-GB"), "d3": ("globex", "en-US"),
                "d4": ("acme", "en-US"), "d5": ("acme", "de-DE"), "d6": ("acme", "fr-FR"),
            }
            queries = [
                {
                    "qid": qid,
                    "gold_doc_ids": [gold],
                    "eligible_gold_doc_ids": [gold] if docs[gold][0] == "acme" else [],
                    "authorization_predicate": {"tenant": "acme"},
                    "filter_predicate": {"locale": locale},
                }
                for qid, locale, gold in [
                    ("q1", "en-US", "d2"), ("q2", "en-US", "d4"),
                    ("q3", "en-US", "d6"), ("q4", "de-DE", "d5"),
                ]
            ]

            def survivors(predicate):
                return {
                    doc for doc, (tenant, locale) in docs.items()
                    if (tenant, locale) == (predicate["tenant"], predicate["locale"])
                }

            result = rate_against_survivors(queries, survivors)
            print(f"false-exclusion rate: {result.rate:.0%}")
            print("lost their document:", [r.qid for r in result.rows if r.gold_excluded])
            """
        ),
        md(
            """
            Now 100 SciFact queries. Their filters are invented, and about 30% of them are wrong
            on purpose (`src/rag_evals/data/golden.py`).
            """
        ),
        code(OPEN_INDEX),
        code(
            """
            lines = (settings.golden_dir / "filter_aware.jsonl").read_text().splitlines()
            rows = [json.loads(line) for line in lines[:100]]
            result = rate_against_survivors(rows, store.survivor_ids)
            print(f"wrong filters: {sum(row['corrupted'] for row in rows)}")
            print(f"false-exclusion rate: {result.n_excluded} of {result.n_queries}")
            """
        ),
        md(
            """
            Recall@10 falls too, but it does not name the filter as the cause. And it does not
            fall at all if you take the relevant documents from the filtered list: the queries
            that lost their document then disappear from the average.
            """
        ),
        code(
            """
            from statistics import fmean

            from rag_evals.evaluation.retrieval import recall_at_k
            from rag_evals.retrieval.dense import DenseRetriever

            dense = DenseRetriever(store=store)
            fixed_gold, gold_after_filter = [], []
            for row in rows:
                predicate = row["filter_predicate"] | row["authorization_predicate"]
                found = [h.doc_id for h in dense(row["query"], limit=30, predicates=predicate)]
                eligible = set(row["eligible_gold_doc_ids"])
                fixed_gold.append(recall_at_k(found, eligible, 10))
                if left := eligible & store.survivor_ids(predicate):
                    gold_after_filter.append(recall_at_k(found, left, 10))

            print(f"Recall@10, right: {fmean(fixed_gold):.2f} over {len(fixed_gold)} queries")
            print(
                f"Recall@10 with relevant documents taken after the filter, wrong: "
                f"{fmean(gold_after_filter):.2f} over {len(gold_after_filter)} queries"
            )
            store.close()
            """
        ),
    ],
    "05_faithfulness": [
        md(
            """
            # 05: Faithfulness

            Split an answer into claims and check each claim against the context. Here code does
            both: a claim passes if each of its longer words occurs in the context.
            """
        ),
        code(
            """
            from rag_evals.evaluation.faithfulness import faithfulness

            context = (
                "Mars has two moons, Phobos and Deimos. "
                "NASA's Curiosity rover landed on Mars in 2012."
            )
            answer = (
                "Mars has two moons. Phobos and Deimos orbit Mars. "
                "Mars has a thick atmosphere. Curiosity landed in 2012."
            )
            result = faithfulness(answer, context, use_heuristic=True)
            for verdict in result.verdicts:
                print("supported    " if verdict.supported else "not supported", verdict.claim)
            print(f"faithfulness = {result.score:.2f}")
            """
        ),
        md(
            """
            The second claim is true, but the word "orbit" is not in the context. The word check
            also accepts a claim that says the opposite of the context:
            """
        ),
        code(
            """
            wrong = "The moons of Mars are not Phobos and Deimos."
            print(faithfulness(wrong, context, use_heuristic=True).score)
            """
        ),
        md(
            """
            A judge reads the meaning: `faithfulness(answer, context, llm=LLM(mode="live"))`. It
            costs one call for the list of claims and one call for each claim.
            """
        ),
    ],
    "06_lost_in_the_middle": [
        md(
            """
            # 06: Does the place of the right passage matter?

            The test puts the right passage first, in the middle and last, and asks the same
            question each time. A stand-in for the model shows what the test finds: it reads only
            the first and the last passage.
            """
        ),
        code(
            """
            from rag_evals.evaluation.lost_in_middle import position_stratified_eval
            from rag_evals.types import RetrievalHit


            class ReadsOnlyTheEnds:
                def ask(self, prompt, *, system=None):
                    passages = prompt.split("Question:")[0].strip().split("\\n\\n")
                    return "Paris" if "Paris" in passages[0] + passages[-1] else "I don't know."


            gold = RetrievalHit("gold", 1.0, text="The capital of France is Paris.")
            others = [RetrievalHit(f"d{i}", 0.0, text=f"Other passage {i}.") for i in range(6)]
            result = position_stratified_eval(
                "What is the capital of France?",
                gold,
                others,
                is_correct=lambda answer: "Paris" in answer,
                llm=ReadsOnlyTheEnds(),
            )
            for position, accuracy in result.accuracy_by_position.items():
                print(f"{position:>6}: {accuracy:.0%} correct")
            """
        ),
        md(
            """
            For a real model, pass `llm=LLM(mode="live")` and use many questions with long
            passages. One question per position is not enough to compare models.
            """
        ),
    ],
    "07_llm_as_judge": [
        md(
            """
            # 07: Is the judge fair to both places?

            A judge that compares two answers can prefer the one it sees first. The test asks
            twice, with the answers swapped. Two stand-ins for the judge show both outcomes.
            """
        ),
        code(
            """
            import json

            from rag_evals.evaluation.llm_judge import measure_position_bias
            from rag_evals.evaluation.schemas import Preference


            def preference(winner):
                return Preference(evidence_observation="", explanation="", winner=winner)


            class AlwaysFirst:
                def structured(self, prompt, schema, *, system):
                    return preference("A")


            class PrefersShort:
                def structured(self, prompt, schema, *, system):
                    pair = json.loads(prompt)
                    a, b = pair["A"]["answer"], pair["B"]["answer"]
                    return preference("A" if len(a) < len(b) else "B")


            pairs = [
                (
                    "What is the capital of France?",
                    "Paris.",
                    "The capital of France is the city of Paris.",
                ),
                (
                    "Who painted the Mona Lisa?",
                    "The Mona Lisa was painted by Leonardo da Vinci.",
                    "Leonardo da Vinci.",
                ),
            ]
            for judge in (AlwaysFirst(), PrefersShort()):
                bias = measure_position_bias(pairs, llm=judge)
                print(
                    f"{type(judge).__name__:>12}: position bias {bias.position_bias:+.2f}, "
                    f"same winner after the swap in {bias.swap_consistency:.0%} of pairs"
                )
            """
        ),
        md(
            """
            0.5 is the largest possible bias: the first answer always wins. For a real judge, pass
            `llm=LLM(mode="live")`. Each pair costs two calls.

            All judges here are OpenAI models. `alternate_judges` lists the ones that did not
            write the answer. Another model of the same provider can still share its errors.
            """
        ),
        code(
            """
            from rag_evals.evaluation.llm_judge import alternate_judges

            for generator in ("gpt-5.6-luna", "gpt-5.6-terra"):
                print(generator, "->", [str(judge) for judge in alternate_judges(generator)])
            """
        ),
    ],
    "08_full_eval_dashboard": [
        md(
            """
            # 08: All results of one run

            The same numbers that `make eval-fast` prints, as tables.
            """
        ),
        code(
            """
            import pandas as pd
            from IPython.display import display

            from rag_evals.evaluation.runner import run_suite

            result = run_suite(suite="all", limit=50)
            """
        ),
        code(
            """
            names = ["recall_at_k", "precision_at_k", "hit_rate_at_k", "ndcg_at_k", "mrr", "map"]
            search = pd.Series({name: result["retrieval"][name] for name in names}, name="value")
            display(search.to_frame().round(3))
            display(pd.DataFrame(result["latency"]).T.round(0))
            """
        ),
        code(
            """
            filters = result["filter_exclusion"]
            print(f"false-exclusion rate: {filters['n_excluded']} of {filters['n_queries']}")
            display(pd.DataFrame(result["generation"]["metrics"]).T[["mean", "n_scored"]])
            display(pd.DataFrame(result["gates"]))
            """
        ),
    ],
    "09_benchmark": [
        md(
            """
            # 09: Chunk settings and embedding models

            Run `make benchmark` first. It writes `report/benchmark.json`.
            """
        ),
        code(
            """
            import json
            from pathlib import Path

            import matplotlib.pyplot as plt
            import pandas as pd
            from IPython.display import display

            benchmark = json.loads(Path("../report/benchmark.json").read_text())
            METRICS = ["recall_at_10", "ndcg_at_10", "mrr"]


            def show(rows, title):
                if not rows:
                    print(f"{title}: not in this report")
                    return
                table = pd.DataFrame(rows).set_index("config")
                display(table[["n_queries", "n_chunks", "index_secs", *METRICS]].round(3))
                table[METRICS].plot(kind="bar", figsize=(8, 4), title=title, ylim=(0, 1), rot=15)
                plt.tight_layout()
                plt.show()
            """
        ),
        code('show(benchmark["chunking_sweep"], "Chunk settings, bge-small-en-v1.5")'),
        code('show(benchmark["embedding_sweep"], "Embedding models, chunks of 256 tokens")'),
        md(
            """
            The next table is empty unless you ran the paid comparison of two OpenAI models:
            `uv run python -m rag_evals.scripts.benchmark --skip-chunking --skip-embedding --live`.
            """
        ),
        code(
            """
            columns = ["model", "n_attempted", "n_failures", "n_invalid", "faithfulness", "correctness"]
            display(pd.DataFrame(benchmark["llm_sweep"], columns=columns))
            """
        ),
    ],
}


def main() -> None:
    for name, cells in NOTEBOOKS.items():
        (FOLDER / f"{name}.ipynb").write_text(notebook(cells) + "\n")


if __name__ == "__main__":
    main()
