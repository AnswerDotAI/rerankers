import pytest
from rerankers.results import Result, RankedResults
from rerankers.documents import Document


def test_ranked_results_functions():
    results = RankedResults(
        results=[
            Result(document=Document(doc_id=0, text="Doc 0"), score=0.9, rank=2),
            Result(document=Document(doc_id=1, text="Doc 1"), score=0.95, rank=1),
        ],
        query="Test Query",
        has_scores=True,
    )
    assert results.results_count() == 2
    top_k = results.top_k(1)
    assert len(top_k) == 1
    assert top_k[0].doc_id == 1
    assert results.get_score_by_docid(0) == 0.9


def test_result_attributes():
    result = Result(document=Document(doc_id=1, text="Doc 1"), score=0.95, rank=1)
    assert result.doc_id == 1
    assert result.text == "Doc 1"
    assert result.score == 0.95
    assert result.rank == 1


@pytest.mark.parametrize("k", [-1, -10, True, 1.5, "2"])
def test_top_k_rejects_invalid_k(k):
    results = RankedResults(
        results=[
            Result(document=Document(doc_id=0, text="Doc 0"), score=0.9),
            Result(document=Document(doc_id=1, text="Doc 1"), score=0.8),
        ],
        query="Test Query",
        has_scores=True,
    )
    # top_k(-1) used to return all but the last result via negative slicing.
    with pytest.raises(ValueError, match="k must be a non-negative integer"):
        results.top_k(k)
    assert results.top_k(0) == []


def test_result_validation_error():
    with pytest.raises(ValueError) as excinfo:
        Result(document=Document(doc_id=2, text="Doc 2"))
    assert "Either score or rank must be provided." in str(excinfo.value)
