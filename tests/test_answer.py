import pytest

from rag_evals.evaluation.answer import deterministic_metrics, token_f1
from rag_evals.evaluation.generation import CODE_METRICS, FIXTURES, load_cases, validate_cases

QUESTION = next(r for r in load_cases(FIXTURES / "generation.jsonl") if r["qid"] == "test-1")

# The figure docs/diagrams/six-checks.svg shows these answers to the question test-1.
# The columns are CODE_METRICS: exact, F1, fact, refusal, source exists, right source.
SCORES = {
    "90 days [logs].": (1, 1, 1, 1, 1, 1),
    "14 days [other].": (0, 0.5, 0, 1, 1, 0),
    "90 days [handbook].": (1, 1, 1, 1, 0, 0),
    "I don't know.": (0, 0, 0, 0, None, 0),
    "Orion retains audit logs for 90 days [logs].": (0, 4 / 9, 1, 1, 1, 1),
    "Orion does not keep audit logs for 90 days [logs].": (0, 4 / 11, 1, 1, 1, 1),
}


@pytest.mark.parametrize("answer", SCORES)
def test_the_six_checks_on_right_and_wrong_answers(answer):
    scores = deterministic_metrics(answer, QUESTION)
    assert tuple(scores) == CODE_METRICS
    assert tuple(scores.values()) == pytest.approx(SCORES[answer])


def test_citation_preserves_word_boundary():
    assert token_f1("red[d3]blue", "red blue") == 1


@pytest.mark.parametrize(
    ("change", "mistake"),
    [
        ({"split": "test"}, "split must be calibration or heldout"),
        ({"answerable": "yes"}, "answerable must be true or false"),
        ({"gold_doc_ids": ["handbook"]}, "gold_doc_ids without a passage: handbook"),
        (
            {"nuggets": []},
            "an answerable question needs reference_answers, nuggets and gold_doc_ids",
        ),
        ({"nuggets": [[]]}, "a nugget has an empty wording"),
    ],
)
def test_a_wrong_label_is_named(change, mistake):
    with pytest.raises(ValueError, match=rf"^Question test-1: {mistake}$"):
        validate_cases([QUESTION | change])


def test_a_missing_field_is_named():
    with pytest.raises(ValueError, match=r"^Question test-1: missing nuggets$"):
        validate_cases([{key: value for key, value in QUESTION.items() if key != "nuggets"}])
