from rerankers.utils import prep_image_docs


def test_prep_image_docs_accepts_empty_candidates():
    assert prep_image_docs([]) == []
