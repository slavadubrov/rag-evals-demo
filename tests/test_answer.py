from rag_evals.evaluation.answer import token_f1


def test_citation_preserves_word_boundary():
    assert token_f1("red[d3]blue", "red blue") == 1
