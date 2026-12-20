import copy
import pickle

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


def test_result_validation_error():
    with pytest.raises(ValueError) as excinfo:
        Result(document=Document(doc_id=2, text="Doc 2"))
    assert "Either score or rank must be provided." in str(excinfo.value)


def test_result_copy_deepcopy_and_pickle_roundtrip():
    doc = Document(doc_id=7, text="Doc 7", metadata={"source": "wiki"})
    result = Result(document=doc, score=0.88, rank=1)

    shallow = copy.copy(result)
    assert shallow.doc_id == 7
    assert shallow.score == 0.88
    assert shallow.rank == 1
    assert shallow.source == "wiki"

    deep = copy.deepcopy(result)
    assert deep is not result
    assert deep.document is not result.document
    assert deep.doc_id == 7
    assert deep.text == "Doc 7"
    assert deep.score == 0.88
    assert deep.rank == 1
    assert deep.source == "wiki"

    unpickled = pickle.loads(pickle.dumps(result))
    assert unpickled.doc_id == 7
    assert unpickled.text == "Doc 7"
    assert unpickled.score == 0.88
    assert unpickled.rank == 1
    assert unpickled.source == "wiki"

    ranked = RankedResults(results=[result], query="test", has_scores=True)
    unpickled_ranked = pickle.loads(pickle.dumps(ranked))
    assert unpickled_ranked.query == "test"
    assert unpickled_ranked.has_scores is True
    assert unpickled_ranked.results_count() == 1
    assert unpickled_ranked[0].doc_id == 7
    assert unpickled_ranked[0].score == 0.88


def test_result_missing_attribute_raises_attribute_error():
    result = Result(document=Document(doc_id=1, text="Doc 1"), score=0.5, rank=1)
    with pytest.raises(AttributeError):
        _ = result.nonexistent_attr
    with pytest.raises(AttributeError):
        _ = result.__custom_dunder__
