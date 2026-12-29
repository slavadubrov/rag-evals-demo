"""The commands that the README shows, with small data and a scripted model."""

import json
from collections import Counter

import pytest
from typer.testing import CliRunner

from rag_evals import cli
from rag_evals.data import golden
from rag_evals.evaluation import runner
from rag_evals.ingest.pipeline import build_index

HEADER = "| check         | mean  | answers scored | invalid |"


def run(*arguments: str):
    return CliRunner().invoke(cli.app, ["eval", *arguments])


@pytest.fixture(autouse=True)
def empty_working_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def test_offline_needs_nothing(folders):
    result = run("--suite", "offline")
    assert result.exit_code == 0, result.output
    table = result.output.split(HEADER)[1].split("##")[0]
    assert table.count("1.000") == 6
    assert "Faithfulness" not in table
    saved = json.loads((folders / "report" / "offline.json").read_text())
    assert saved["generation"]["replay"] is True


def test_one_line_instead_of_a_traceback(folders, monkeypatch):
    result = run("--suite", "all")
    assert (result.exit_code, result.stderr) == (
        2,
        "Error: There is no complete index. Run `make index` first.\n",
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    result = run("--suite", "generation", "--live")
    assert result.exit_code == 2
    assert result.stderr.startswith("Error: OPENAI_API_KEY is not set.")


def test_a_live_run_makes_41_calls(folders, fake_openai):
    result = run("--suite", "generation", "--live")
    assert result.exit_code == 0, result.output
    assert Counter(fake_openai.schemas) == {
        "Support": 12,  # 6 to test the judge, then 2 for each of the 3 answers with a claim
        "GroundedAnswer": 5,
        "Claims": 8,  # citation support asks for claims only if the answer cites something
        "NuggetCoverage": 6,
        "Rating": 10,
    }
    assert len(fake_openai.schemas) == 41
    # The first question, after the 6 calls that test the judge: 1 answer and 8 to judge it.
    assert fake_openai.schemas[6:15] == [
        "GroundedAnswer",
        "NuggetCoverage",
        "NuggetCoverage",
        "Claims",
        "Support",
        "Claims",
        "Support",
        "Rating",
        "Rating",
    ]


def test_an_invented_quote_cancels_the_score_and_fails_the_command(folders, fake_openai):
    good_reply = fake_openai.reply

    def invented_quote(schema, question):
        reply = good_reply(schema, question)
        if schema == "Support" and "Orion" in question["context"]:
            reply["evidence_quote"] = "Orion keeps audit logs for 90 days"
        return reply

    fake_openai.reply = invented_quote
    result = run("--suite", "generation", "--live")
    assert result.exit_code == 1
    saved = json.loads((folders / "report" / "generation.json").read_text())
    first = saved["generation"]["rows"][0]
    assert first["answer"] == "90 days [logs]."
    assert (first["faithfulness"]["score"], first["faithfulness"]["status"]) == (None, "invalid")
    assert [g["name"] for g in saved["gates"] if not g["pass"]] == ["Invalid judgments"]


def test_search_and_filters(word_models, small_corpus):
    build_index(small_corpus)
    golden.build_all()
    result = runner.run_suite(suite="all", quality_gates=True)
    assert result["retrieval"]["n_queries"] == 3
    assert result["retrieval"]["errors"] == []
    assert result["filter_exclusion"]["clean"]["n_excluded"] == 0
    assert {g["name"] for g in result["gates"]} == {
        "Queries without a result",
        "Recall@10",
        "MRR",
        "False exclusion with right filters",
        "Failed answers",
    }
