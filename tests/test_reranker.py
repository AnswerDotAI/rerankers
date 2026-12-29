from rerankers.reranker import Reranker


def test_api_provider_without_default_for_language_returns_none():
    # "jina" only ships an "en" default and has no "other" fallback, so asking
    # for another language must abort gracefully (like the non-API path in
    # _get_defaults) instead of raising KeyError: 'other'.
    assert Reranker("jina", lang="fr", verbose=0) is None
    assert Reranker("voyage", lang="zh", verbose=0) is None
