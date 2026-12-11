from unittest.mock import patch

from rerankers.models.api_rankers import APIRanker
from rerankers.utils import prep_docs


def test_prep_docs_accepts_empty_list():
    assert prep_docs([]) == []


@patch("rerankers.models.api_rankers.requests.post")
def test_rank_with_no_docs_returns_empty_results_without_a_request(mock_post):
    ranker = APIRanker(model="rerank-v3.5", api_key="unused", api_provider="cohere")

    result = ranker.rank(query="quartz", docs=[])

    assert result.results == []
    assert result.query == "quartz"
    mock_post.assert_not_called()
