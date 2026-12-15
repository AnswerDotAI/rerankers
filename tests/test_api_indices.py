import pytest

pytest.importorskip("requests")
from rerankers.documents import Document
from rerankers.models.api_rankers import APIRanker


@pytest.mark.parametrize("index", [-1, 2, True, False, 0.0, "0", None])
@pytest.mark.parametrize("provider", ["cohere", "jina"])
def test_invalid_result_index(index, provider):
    ranker = APIRanker("test", "unused", provider)
    docs = [Document("first"), Document("last")]
    response = {"results": [{"index": index, "relevance_score": 0.9}]}

    with pytest.raises(ValueError, match=rf"document index .* from {provider}\b"):
        ranker._parse_response(response, docs)


def test_result_indices_reorder_original_documents():
    ranker = APIRanker("test", "unused", "pinecone")
    docs = [Document("same", doc_id="a"), Document("same", doc_id="b")]
    response = {"data": [{"index": 1, "score": 0.9}, {"index": 0, "score": 0.2}]}

    results = ranker._parse_response(response, docs)

    assert results[0].document is docs[1]
    assert results[1].document is docs[0]
    assert [(r.rank, r.score) for r in results] == [(1, 0.9), (2, 0.2)]
