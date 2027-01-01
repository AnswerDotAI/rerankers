import pytest

from rerankers.documents import Document
from rerankers.utils import make_documents, prep_docs, prep_image_docs


def test_prep_docs_empty_list():
    assert prep_docs([]) == []
    assert prep_image_docs([]) == []
    with pytest.raises(ValueError, match="doc_ids must have the same length"):
        prep_docs([], doc_ids=[1])


@pytest.mark.parametrize(
    "docs,kwargs",
    [
        (["a", "b"], {"doc_ids": [1]}),
        (["a"], {"doc_ids": [1, 2]}),
        (["a", "b"], {"metadata": [{}]}),
        (["a"], {"metadata": [{}, {}]}),
        ([Document(text="a"), Document(text="b")], {"doc_ids": [1]}),
        ([Document(text="a")], {"metadata": [{}, {}]}),
    ],
)
def test_prep_docs_rejects_mismatched_parallel_lists(docs, kwargs):
    with pytest.raises(ValueError, match="must have the same length as docs"):
        prep_docs(docs, **kwargs)


def test_prep_docs_matching_lengths_still_work():
    docs = prep_docs(["a", "b"], doc_ids=[10, 20], metadata=[{"x": 1}, {"y": 2}])
    assert [d.doc_id for d in docs] == [10, 20]
    assert [d.metadata for d in docs] == [{"x": 1}, {"y": 2}]


def test_make_documents_rejects_mismatched_doc_ids():
    with pytest.raises(ValueError, match="doc_ids must have the same length"):
        make_documents(["a", "b"], doc_ids=[1])
    with pytest.raises(ValueError, match="doc_ids must have the same length"):
        make_documents(["a"], doc_ids=[1, 2])
