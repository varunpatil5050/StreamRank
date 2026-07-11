"""Streaming tests: serde determinism, consumer idempotency (the at-least-once
correctness gate), restart equivalence, rolling buckets, history merge.
Redis tests use db 9 (flushed per test) and skip if Redis is unreachable."""

import numpy as np
import pytest

from streamrank.streaming.consumer import apply_event
from streamrank.streaming.events import InteractionEvent


@pytest.fixture()
def r():
    redis_lib = pytest.importorskip("redis")
    client = redis_lib.Redis.from_url("redis://localhost:6379/9",
                                      socket_connect_timeout=0.5)
    try:
        client.ping()
    except Exception:
        pytest.skip("redis not reachable")
    client.flushdb()
    yield client
    client.flushdb()


def test_event_id_is_deterministic():
    a = InteractionEvent.make(1, 2, 100, 1.5, "replay")
    b = InteractionEvent.make(1, 2, 100, 1.5, "replay")
    c = InteractionEvent.make(1, 2, 100, 1.5, "live")  # source distinguishes
    assert a.event_id == b.event_id
    assert a.event_id != c.event_id


def test_serde_roundtrip():
    ev = InteractionEvent.make(7, 42, 1598900000, 2.5, "live",
                               event_type="like", session_id="s1", dwell_ms=1200)
    back = InteractionEvent.from_json(ev.to_json())
    assert back == ev


def test_apply_event_idempotent(r):
    ev = InteractionEvent.make(1, 10, 1000, 2.0, "replay")
    assert apply_event(r, ev) is True
    assert apply_event(r, ev) is False  # duplicate detected
    assert r.llen("u:1:seq") == 1
    assert int(r.hget("u:1:agg", "cnt")) == 1
    assert int(r.hget("u:1:agg", "engaged")) == 1  # w=2.0 >= tau


def test_restart_equivalence(r):
    """Redelivering an entire batch (crash -> replay from last commit) must not change
    Redis state — the spec's kill/restart acceptance at the unit level."""
    events = [InteractionEvent.make(5, i, 2000 + i, 0.5 + i * 0.3, "replay")
              for i in range(10)]
    for ev in events:
        apply_event(r, ev)
    snapshot = (r.lrange("u:5:seq", 0, -1), r.hgetall("u:5:agg"))
    dupes = sum(0 if apply_event(r, ev) else 1 for ev in events)  # "restart" redelivery
    assert dupes == 10
    assert (r.lrange("u:5:seq", 0, -1), r.hgetall("u:5:agg")) == snapshot


def test_seq_capped_and_newest_first(r):
    for i in range(60):
        apply_event(r, InteractionEvent.make(2, i, 3000 + i, 1.0, "replay"))
    assert r.llen("u:2:seq") == 50
    newest = r.lrange("u:2:seq", 0, 0)[0].decode()
    assert newest.startswith("59:")


def test_hourly_item_buckets(r):
    apply_event(r, InteractionEvent.make(1, 99, 7200, 2.0, "replay"))    # hour 2
    apply_event(r, InteractionEvent.make(2, 99, 7300, 0.1, "replay"))    # hour 2
    apply_event(r, InteractionEvent.make(3, 99, 10800, 1.5, "replay"))   # hour 3
    h2 = {k.decode(): int(v) for k, v in r.hgetall("i:99:s:2").items()}
    assert h2 == {"imp": 2, "engaged": 1}
    assert int(r.hget("i:99:s:3", "imp")) == 1


def test_history_merge_batch_plus_online():
    from streamrank.serving.history import HistoryProvider

    hp = HistoryProvider.__new__(HistoryProvider)  # bypass disk-loading __init__
    hp.users = np.array([7], dtype=np.int32)
    hp.offsets = np.array([0, 3], dtype=np.int64)
    hp.items = np.array([10, 11, 12], dtype=np.int32)
    hp.ts = np.array([100, 200, 300], dtype=np.int64)
    hp.wb = np.array([4, 0, 5], dtype=np.int8)
    hp.upos = {7: 0}
    hp.w_engaged_bucket = 4

    class FakeRedisState:
        components = {"redis": True}
        w_edges = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5])

        class redis:  # noqa: N801 — mimic attribute access
            @staticmethod
            def lrange(key, a, b):
                # newest-first: one event newer than batch (ts 400), one older (ts 250)
                return [b"20:400:2.0", b"19:250:1.0"]

    hp.state = FakeRedisState()
    h = hp.get(7, max_len=10)
    assert h["source"] == "batch+online"
    # batch [10,11,12] + only the ts>300 online event (item 20); ts-250 event dropped
    assert h["items"].tolist() == [10, 11, 12, 20]
    assert h["ts"].tolist() == [100, 200, 300, 400]
