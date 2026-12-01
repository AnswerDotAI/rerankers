import pytest

from rerankers import Reranker


@pytest.mark.parametrize(
    ("first_id", "second_id"),
    [
        ('"0"', '"1"'),
        ("'0'", "'1'"),
        ("0", "1"),
    ],
    ids=["double-quoted", "single-quoted", "unquoted"],
)
def test_rank_matches_scores_to_document_ids(monkeypatch, first_id, second_id):
    pytest.importorskip("litellm")
    ranker = Reranker(
        "offline-test", model_type="llm-relevance-filter", verbose=0
    )
    response = (
        f"<document id={second_id}><answer>RELEVANT</answer></document>\n"
        f"<document id={first_id}><answer>NOT_RELEVANT</answer></document>"
    )
    monkeypatch.setattr(ranker, "_get_completion", lambda prompt: response)

    results = ranker.rank("query", ["irrelevant text", "relevant text"])

    assert [(result.doc_id, result.score) for result in results] == [
        (1, 1.0),
        (0, 0.0),
    ]
