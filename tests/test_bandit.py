"""Phase 4 tests: oracle semantics, re-rank behavior, LinUCB learning + propensities,
OPE estimators against synthetic ground truth."""

import numpy as np
import pytest

from streamrank.bandit.linucb import EpsGreedyLinUCB
from streamrank.bandit.ope import (
    dr,
    ess,
    fit_qhat,
    importance_weights,
    ips,
    snips,
    true_value,
)
from streamrank.bandit.oracle import RewardOracle
from streamrank.multiobjective.rerank import greedy_rerank, ild


def make_oracle():
    m = np.array([[1.0, 2.0, np.nan],
                  [0.5, np.nan, 3.0]], dtype=np.float32)
    return RewardOracle(m, np.array([10, 20]), np.array([100, 200, 300]))


def test_oracle_reward_and_coverage():
    o = make_oracle()
    r, cov = o.slate_reward(10, np.array([100, 200]))
    assert r == pytest.approx(1.5)
    assert cov == pytest.approx(1.0)
    # missing cell excluded from mean, coverage reflects it
    r, cov = o.slate_reward(10, np.array([100, 300]))
    assert r == pytest.approx(1.0)
    assert cov == pytest.approx(0.5)
    # unknown user / no supported items -> NaN
    assert np.isnan(o.slate_reward(99, np.array([100]))[0])


def _candidates(n=40, d=8, seed=0):
    rng = np.random.default_rng(seed)
    emb = rng.standard_normal((n, d))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    U = rng.random(n)
    age = rng.uniform(0, 30, n)
    return U, emb, age


def test_rerank_pure_engagement_is_topk():
    U, emb, age = _candidates()
    sel = greedy_rerank(U, emb, age, 1.0, 0.0, 0.0, k=10)
    assert sel.tolist() == np.argsort(-U)[:10].tolist()


def test_rerank_diversity_weight_increases_ild():
    U, emb, age = _candidates()
    s0 = greedy_rerank(U, emb, age, 1.0, 0.0, 0.0, k=10)
    s1 = greedy_rerank(U, emb, age, 1.0, 2.0, 0.0, k=10)
    assert ild(emb[s1]) > ild(emb[s0])


def test_rerank_freshness_prefers_new():
    U, emb, age = _candidates()
    s0 = greedy_rerank(U, emb, age, 1.0, 0.0, 0.0, k=10)
    s1 = greedy_rerank(U, emb, age, 1.0, 0.0, 5.0, k=10)
    assert age[s1].mean() < age[s0].mean()


def test_linucb_learns_best_arm_and_propensities():
    rng = np.random.default_rng(0)
    d = 4
    theta_true = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [-1.0, 0, 0, 0]])
    b = EpsGreedyLinUCB(["a", "b", "c"], d=d, epsilon=0.1, seed=0)
    for _ in range(1500):
        x = np.append(rng.standard_normal(d - 1), 1.0)
        arm, prop = b.select(x)
        greedy = b.greedy_arm(x)
        # propensity law: eps/K + (1-eps) if greedy else eps/K
        expected = 0.1 / 3 + (0.9 if arm == greedy else 0.0)
        assert prop == pytest.approx(expected)
        r = theta_true[arm] @ x + rng.normal(0, 0.1)
        b.update(arm, x, r)
    # on a context where arm 0 is clearly best, the greedy choice agrees
    hits = sum(b.greedy_arm(np.array([2.0, 0.0, 0.0, 1.0])) == 0 for _ in range(10))
    assert hits == 10


def _synthetic_logs(n_users=60, n_arms=3, rounds=6000, eps=0.2, seed=1):
    """Logged bandit data with KNOWN per-(user, arm) expected rewards."""
    rng = np.random.default_rng(seed)
    X = np.hstack([rng.standard_normal((n_users, 3)), np.ones((n_users, 1))])
    theta = rng.standard_normal((n_arms, 4))
    rewards = X @ theta.T + 2.0                      # (users, arms), all positive-ish
    pre = {"X": X, "rewards": rewards, "users": np.arange(n_users), "arms": list("abc")}
    log = {"user_idx": rng.integers(0, n_users, rounds)}
    greedy = rewards.argmax(1)                       # behavior greedy = true best
    explore = rng.random(rounds) < eps
    rand_arm = rng.integers(0, n_arms, rounds)
    log["arm"] = np.where(explore, rand_arm, greedy[log["user_idx"]])
    log["propensity"] = eps / n_arms + (1 - eps) * (
        log["arm"] == greedy[log["user_idx"]])
    log["reward"] = rewards[log["user_idx"], log["arm"]]
    return pre, log


def test_ips_snips_dr_agree_with_truth():
    pre, log = _synthetic_logs()
    # target: a fixed policy differing from behavior (arm 0 for everyone)
    target = np.zeros(len(pre["users"]), dtype=np.int64)
    truth = true_value(pre, target)
    w = importance_weights(log, target)
    v_ips = ips(log, w)
    v_snips = snips(log, w)
    theta = fit_qhat(log, pre["X"], 3)
    v_dr = dr(log, w, pre["X"], theta, target)
    assert v_ips == pytest.approx(truth, rel=0.15)
    assert v_snips == pytest.approx(truth, rel=0.15)
    assert v_dr == pytest.approx(truth, rel=0.05)   # DR should be tightest (linear world)


def test_ess_and_clipping():
    w = np.array([1.0, 1.0, 1.0, 1.0])
    assert ess(w) == pytest.approx(4.0)
    w2 = np.array([4.0, 0.0, 0.0, 0.0])
    assert ess(w2) == pytest.approx(1.0)
    # clipping can only pull IPS toward zero-weight bias (here: downward)
    pre, log = _synthetic_logs()
    target = np.zeros(len(pre["users"]), dtype=np.int64)
    w = importance_weights(log, target)
    assert ips(log, w, clip=2.0) <= ips(log, w) + 1e-12
