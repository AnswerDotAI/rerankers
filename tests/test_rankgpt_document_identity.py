import pytest

from rerankers.documents import Document


@pytest.mark.parametrize(
    "rank_start, permutation, expected_order",
    [
        (0, "[3] > [2] > [1]", [2, 1, 0]),
        (1, "[2] > [1]", [0, 2, 1]),
    ],
)
def test_rankgpt_preserves_documents_with_identical_text(
    monkeypatch, rank_start, permutation, expected_order
):
    pytest.importorskip("litellm")
    from rerankers.models.rankgpt_rankers import RankGPTRanker

    docs = [
        Document("Shared passage", doc_id="a", metadata={"source": "manual"}),
        Document("Another passage", doc_id="b", metadata={"source": "guide"}),
        Document("Shared passage", doc_id="c", metadata={"source": "faq"}),
    ]
    ranker = RankGPTRanker("test-model", api_key="unused", verbose=0)
    monkeypatch.setattr(ranker, "_query_llm", lambda messages: permutation)

    results = ranker.rank("query", docs, rank_start=rank_start, rank_end=len(docs))

    expected_docs = [docs[i] for i in expected_order]
    assert [result.doc_id for result in results] == [doc.doc_id for doc in expected_docs]
    assert [result.document for result in results] == expected_docs
