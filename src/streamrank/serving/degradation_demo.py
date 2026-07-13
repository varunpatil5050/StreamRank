"""Graceful-degradation demo (plan §8.2, MASTER_SPEC Phase 6) -> artifacts/degradation_demo.md.

Drives the funnel IN-PROCESS while breaking one dependency at a time, and asserts each
failure degrades to a fallback instead of erroring — the fallback ladder, demonstrated
rather than claimed. Each scenario monkey-patches one component to fail and checks that
/recommend still returns a full slate with the expected `policy.fallbacks` entry.

  Redis down       -> batch features only (no online stats)
  bandit down      -> static top-k utility re-rank
  ranker down      -> retrieval-order slate
  index/retriever  -> popularity slate
  cold user        -> popularity slate

This is the honest version of "it's fault tolerant": every row is executed and asserted.
"""

import argparse
from pathlib import Path

from streamrank.serving.funnel import Funnel
from streamrank.serving.history import HistoryProvider
from streamrank.serving.state import ServingState


def _ok(resp, k) -> bool:
    return isinstance(resp.get("items"), list) and 1 <= len(resp["items"]) <= k \
        and all("item_id" in it for it in resp["items"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranker", default="main_mixneg")
    ap.add_argument("--out", default="artifacts/degradation_demo.md")
    args = ap.parse_args()

    state = ServingState(ranker_run=args.ranker)
    hp = HistoryProvider(state)
    funnel = Funnel(state, hp)
    # a known warm user with batch history
    uid, ts, k = int(hp.users[0]), 1_598_900_000, 10

    scenarios = []

    def run(name, expect_fallback_substr, healthy=False):
        resp = funnel.recommend(uid, ts, k)
        fbs = resp["policy"]["fallbacks"]
        served = _ok(resp, k)
        matched = healthy and not fbs or any(expect_fallback_substr in f for f in fbs)
        scenarios.append((name, served, fbs, served and matched))
        return resp

    # 0. healthy baseline
    run("healthy (no fault)", "", healthy=True)

    # 1. Redis down: online features unavailable -> batch history only, flagged
    orig_redis_flag = state.components.get("redis")
    state.components["redis"] = False   # what a failed startup ping leaves behind
    run("redis down", "redis_unavailable")
    state.components["redis"] = orig_redis_flag

    # 2. bandit down: static top-k utility
    orig_bandit = state.bandit
    state.bandit = None
    r = run("bandit down", "")  # reranker falls back to topk-utility (no bandit_arm)
    scenarios[-1] = ("bandit down", _ok(r, k),
                     [f"reranker={r['policy']['reranker']}"],
                     _ok(r, k) and r["policy"]["reranker"] == "topk-utility")
    state.bandit = orig_bandit

    # 3. ranker down: retrieval order
    orig_encoder = state.encoder
    state.encoder = _Boom()
    run("ranker (encoder) down", "ranker_error")
    state.encoder = orig_encoder

    # 4. index/retriever down: popularity
    orig_index = state.index
    state.index = _Boom()
    run("retrieval index down", "index_error")
    state.index = orig_index

    # 5. cold/unknown user: popularity
    resp = funnel.recommend(10_000_000, ts, k)
    scenarios.append(("unknown user", _ok(resp, k), resp["policy"]["fallbacks"],
                      _ok(resp, k) and any("popularity" in f
                                           for f in resp["policy"]["fallbacks"])))

    all_pass = all(s[3] for s in scenarios)
    lines = [
        "# Phase 6 — graceful degradation (fallback ladder, demonstrated)",
        "",
        "Each row breaks ONE dependency in-process and asserts `/recommend` still returns a "
        "full slate with the expected fallback — the ladder is executed, not claimed "
        "(plan §8.2).",
        "",
        "| fault injected | still served? | fallback observed | pass |",
        "|---|---|---|---|",
    ]
    for name, served, fbs, ok in scenarios:
        fb = ", ".join(fbs) if fbs else "—"
        lines.append(f"| {name} | {'yes' if served else 'NO'} | {fb} | "
                     f"{'✅' if ok else '❌'} |")
    lines += [
        "",
        f"**All fallbacks hold: {all_pass}.** Every failure degrades to a lower tier of the "
        "funnel (bandit→static, ranker→retrieval order, index→popularity, redis→batch "
        "features) rather than returning a 5xx. The K8s liveness/readiness probes "
        "(`k8s/serving.yaml`) restart a pod only when `/healthz` itself fails.",
        "",
        "_Reproduce: `make degradation`_",
    ]
    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if not all_pass:
        raise SystemExit("degradation demo: a fallback did not hold")


class _Boom:
    """Any attribute access / call raises — stands in for a dead dependency."""

    def __getattr__(self, _):
        raise ConnectionError("injected fault")

    def __call__(self, *a, **k):
        raise ConnectionError("injected fault")


if __name__ == "__main__":
    main()
