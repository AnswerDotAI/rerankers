from unittest.mock import Mock

import pytest

from rerankers.documents import Document
from rerankers.models.ranker import BaseRanker
from rerankers.results import RankedResults, Result


def test_as_langchain_compressor_with_core_only():
    lc = pytest.importorskip("langchain_core.documents")
    model = Mock(spec=BaseRanker)
    model.rank.return_value = RankedResults(
        [Result(Document(doc_id=1, text="second"), score=0.9)], query="q", has_scores=True
    )
    docs = [lc.Document(page_content=text) for text in ("first", "second")]

    compressor = BaseRanker.as_langchain_compressor(model, k=1)
    result = compressor.compress_documents(docs, "q")

    assert result == [docs[1]]
    assert result[0].metadata["relevance_score"] == 0.9
    model.rank.assert_called_once_with(query="q", docs=["first", "second"])
