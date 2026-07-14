"""FastAPI serving app (plan §8; contract in api/openapi.yaml).

Endpoints: POST /recommend, POST /feedback, GET /healthz, GET /metrics.
Prometheus histograms carry per-stage latency; the fallback ladder is surfaced in the
response policy and counted. For Phase 2, /feedback writes the event straight to the Redis
history list so the live-update demo works today; Phase 3 replaces that direct write with the
Kafka -> consumer -> Redis path (stated honestly).
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field

from streamrank.serving.funnel import Funnel
from streamrank.serving.history import HistoryProvider
from streamrank.serving.state import ServingState
from streamrank.streaming.events import TOPIC_INTERACTIONS, InteractionEvent

# buckets carry sub-5ms resolution: the funnel runs ~3ms end-to-end, far under the 60ms
# budget the coarse spec buckets assumed, so without fine low-end buckets every stage
# collapses into one bucket and per-stage percentiles are indistinguishable.
STAGE_LAT = Histogram("streamrank_request_duration_seconds", "per-stage latency", ["stage"],
                      buckets=(.0005, .001, .002, .003, .005, .01, .025, .05, .1, .25, .5))
REQS = Counter("streamrank_requests_total", "requests", ["endpoint", "status"])
FALLBACKS = Counter("streamrank_fallback_total", "funnel fallbacks", ["stage"])
BANDIT_ARM = Counter("streamrank_bandit_arm_total", "bandit arm selections", ["arm"])
CACHE_HITS = Counter("streamrank_cache_hits_total", "cache hits", ["cache"])
CACHE_MISSES = Counter("streamrank_cache_misses_total", "cache misses", ["cache"])
MODEL_VERSION = Gauge("streamrank_model_version", "loaded model versions (info gauge)",
                      ["component", "version"])

CACHE_TTL_S = 30


class Context(BaseModel):
    session_id: str
    ts: int
    device: str | None = None


class RecommendRequest(BaseModel):
    user_id: str
    k: int = Field(10, ge=1, le=50)
    context: Context


class FeedbackEvent(BaseModel):
    user_id: str
    item_id: str
    event_type: str
    watch_ratio: float | None = None
    dwell_ms: int | None = None
    session_id: str
    ts: int


@asynccontextmanager
async def lifespan(app: FastAPI):
    ranker = __import__("os").environ.get("RANKER_RUN", "main")
    app.state.state = ServingState(ranker_run=ranker)
    app.state.history = HistoryProvider(app.state.state)
    app.state.funnel = Funnel(app.state.state, app.state.history)
    MODEL_VERSION.labels(component="retriever", version=app.state.state.space_id).set(1)
    MODEL_VERSION.labels(component="ranker", version=ranker).set(1)
    if app.state.state.components.get("bandit"):
        MODEL_VERSION.labels(component="bandit", version="linucb-eps0.1").set(1)
    yield


app = FastAPI(title="StreamRank Serving API", version="1.0", lifespan=lifespan)


def _cache_key(st, user_id: int, k: int) -> str:
    """Keyed by model version so a model swap self-invalidates the cache (plan §8.4)."""
    ver = f"{st.space_id}:{st.rank_meta.get('run', '?')}"
    return f"cache:rec:{user_id}:{k}:{ver}"


@app.post("/recommend")
def recommend(req: RecommendRequest):
    import json
    t0 = time.perf_counter()
    st = app.state.state
    key = _cache_key(st, int(req.user_id), req.k)
    if st.components.get("redis"):
        try:
            hit = st.redis.get(key)
        except Exception:
            hit = None
        if hit is not None:
            CACHE_HITS.labels(cache="response").inc()
            REQS.labels(endpoint="recommend", status="200").inc()
            resp = json.loads(hit)
            resp["cached"] = True
            resp["_server_ms"] = round((time.perf_counter() - t0) * 1000, 3)
            return resp
        CACHE_MISSES.labels(cache="response").inc()

    resp = app.state.funnel.recommend(int(req.user_id), req.context.ts, req.k)
    for stage, ms in resp["stage_latencies_ms"].items():
        STAGE_LAT.labels(stage=stage).observe(ms / 1000.0)
    for fb in resp["policy"]["fallbacks"]:
        FALLBACKS.labels(stage=fb.split("->")[0]).inc()
    if resp["policy"].get("bandit_arm"):
        BANDIT_ARM.labels(arm=resp["policy"]["bandit_arm"]).inc()
    REQS.labels(endpoint="recommend", status="200").inc()
    if st.components.get("redis"):
        try:
            st.redis.set(key, json.dumps(resp), ex=CACHE_TTL_S)
        except Exception:
            pass
    resp["cached"] = False
    resp["_server_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    return resp


@app.post("/feedback", status_code=202)
def feedback(ev: FeedbackEvent):
    """Phase 3 path: produce to Kafka `interactions.raw` (source=live); the online-features
    consumer applies it to Redis. Fallback ladder (§8.2): Kafka down -> direct Redis write
    (flagged), so the live-update demo still works with the consumer stopped."""
    st = app.state.state
    w = ev.watch_ratio if ev.watch_ratio is not None else (
        1.0 if ev.event_type in ("watch", "like", "share") else 0.0)
    accepted, path = True, "kafka"
    event = InteractionEvent.make(ev.user_id, ev.item_id, ev.ts, w, "live",
                                  event_type=ev.event_type, session_id=ev.session_id,
                                  dwell_ms=ev.dwell_ms)
    if st.producer is not None:
        try:
            st.producer.produce(TOPIC_INTERACTIONS, key=event.user_id,
                                value=event.to_json())
            st.producer.poll(0)  # serve delivery callbacks; never block the request
        except Exception:
            path = "redis-fallback"
    else:
        path = "redis-fallback"
    if path == "redis-fallback":
        FALLBACKS.labels(stage="feedback").inc()
        try:
            from streamrank.streaming.consumer import apply_event
            apply_event(st.redis, event)
        except Exception:
            accepted = False
    # invalidate this user's cached slate so the next /recommend reflects the event
    if st.components.get("redis"):
        try:
            keys = list(st.redis.scan_iter(f"cache:rec:{ev.user_id}:*", count=100))
            if keys:
                st.redis.delete(*keys)
        except Exception:
            pass
    REQS.labels(endpoint="feedback", status="202").inc()
    return {"accepted": accepted, "path": path}


@app.get("/healthz")
def healthz():
    c = app.state.state.components
    status = "ok" if c["retrieval"] and c["ranking"] else "degraded"
    return {"status": status, "components": c}


@app.get("/metrics")
def metrics():
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)
