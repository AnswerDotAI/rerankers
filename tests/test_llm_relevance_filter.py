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


@pytest.mark.parametrize(
    "default_label, expected", [("RELEVANT", 1.0), ("NOT_RELEVANT", 0.0)]
)
def test_rank_warns_and_uses_default_for_missing_documents(
    monkeypatch, default_label, expected
):
    pytest.importorskip("litellm")
    ranker = Reranker(
        "offline-test",
        model_type="llm-relevance-filter",
        verbose=0,
        default_label=default_label,
    )
    response = (
        '<document id="1"><answer>NOT_RELEVANT</answer></document>'
        '<document id="2"><answer>RELEVANT</answer>'
    )
    monkeypatch.setattr(ranker, "_get_completion", lambda prompt: response)

    with pytest.warns(UserWarning, match="Missing document IDs: 0, 2") as caught:
        results = ranker.rank("query", ["omitted", "complete", "truncated"])

    assert len(caught) == 1
    assert {r.doc_id: r.score for r in results} == {0: expected, 1: 0.0, 2: expected}
