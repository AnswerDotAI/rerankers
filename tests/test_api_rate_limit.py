import asyncio
from threading import Barrier
from unittest.mock import Mock

import pytest

from rerankers import Document, Reranker

pytest.importorskip("requests")
from rerankers.models import api_rankers


class Clock:
    now = 0.0

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def post(monkeypatch):
    request = Mock()
    request.return_value.json.return_value = {
        "results": [{"index": 0, "relevance_score": 0.9}]
    }
    monkeypatch.setattr(api_rankers.requests, "post", request)
    return request


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(api_rankers, "monotonic", lambda: clock.now)
    monkeypatch.setattr(api_rankers, "sleep", clock.sleep)
    return clock


def test_default_has_no_limit(post, clock):
    ranker = Reranker("cohere", api_key="test")
    for _ in range(3):
        assert ranker.rank("q", ["doc"])[0].score == 0.9
    assert clock.now == 0
    assert post.call_count == 3


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, "2"])
def test_invalid_limit(limit):
    with pytest.raises(ValueError, match="max_requests_per_minute"):
        Reranker("cohere", api_key="test", max_requests_per_minute=limit)


def test_rolling_window_is_shared_by_rank_and_score(post, clock):
    starts = []

    def record_start(*args, **kwargs):
        starts.append(clock.now)
        return post.return_value

    post.side_effect = record_start
    ranker = Reranker("cohere", api_key="test", max_requests_per_minute=2)
    ranker.rank("q", ["one", "two"])
    clock.now = 10
    assert ranker.score("q", Document(text="doc")) == 0.9

    clock.now = 59.5
    ranker.rank("q", ["doc"])
    ranker.rank("q", ["doc"])
    assert starts == [0, 10, 60, 70]


def test_failed_attempt_counts_only_for_its_instance(post, clock):
    first = Reranker("cohere", api_key="test", max_requests_per_minute=1)
    second = Reranker("cohere", api_key="test", max_requests_per_minute=1)
    post.side_effect = api_rankers.requests.Timeout
    with pytest.raises(api_rankers.requests.Timeout):
        first.rank("q", ["doc"])
    post.side_effect = None
    second.rank("q", ["doc"])
    assert clock.now == 0
    first.rank("q", ["doc"])
    assert clock.now == 60
    assert post.call_count == 3


def test_concurrent_waiters_recheck_the_window(post, clock, monkeypatch):
    ranker = Reranker("cohere", api_key="test", max_requests_per_minute=1)
    ranker.rank("q", ["doc"])

    # Both workers wake at t=60. Only one can take that slot.
    wake = Barrier(2, action=lambda: clock.sleep(60), timeout=5)

    def sleep(seconds):
        assert seconds == 60
        if clock.now == 0:
            wake.wait()
        else:
            clock.sleep(seconds)

    monkeypatch.setattr(api_rankers, "sleep", sleep)

    async def run():
        return await asyncio.gather(
            ranker.rank_async("one", ["doc"]), ranker.rank_async("two", ["doc"])
        )

    assert [result.query for result in asyncio.run(run())] == ["one", "two"]
    assert clock.now == 120
    assert post.call_count == 3
