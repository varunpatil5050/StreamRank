"""Off-policy evaluation (plan §6.3): IPS, SNIPS, DR + the diagnostics without which a
point estimate does not ship (rule 1 applied to causal numbers): effective sample size,
clipping sensitivity, and user-level bootstrap CIs.

Logged data: (x_i via user_idx, a_i, r_i, p_i) from the ε-greedy stream. Target policy
π_e is a deterministic user->arm map. ω_i = 1[a_i = π_e(u_i)] / p_i.

DR's direct model q̂(x, a): per-arm ridge regression fit on the TRAINING half of the log
(the OPE evaluation half stays untouched — fitting q̂ on the eval rounds would leak).
"""

from __future__ import annotations

import numpy as np


def importance_weights(log: dict, target_arms: np.ndarray) -> np.ndarray:
    """target_arms: per-user arm choice of the target policy (indexed by user_idx)."""
    match = (log["arm"] == target_arms[log["user_idx"]]).astype(np.float64)
    return match / log["propensity"]


def ips(log: dict, w: np.ndarray, clip: float | None = None) -> float:
    ww = np.minimum(w, clip) if clip else w
    return float(np.mean(ww * log["reward"]))


def snips(log: dict, w: np.ndarray, clip: float | None = None) -> float:
    ww = np.minimum(w, clip) if clip else w
    denom = ww.sum()
    return float((ww * log["reward"]).sum() / denom) if denom > 0 else float("nan")


def fit_qhat(train_log: dict, X: np.ndarray, n_arms: int, l2: float = 1.0) -> np.ndarray:
    """Per-arm ridge: returns theta (n_arms, d) for q̂(x, a) = theta_a @ x."""
    d = X.shape[1]
    theta = np.zeros((n_arms, d))
    for a in range(n_arms):
        m = train_log["arm"] == a
        if m.sum() < d:
            continue
        Xa = X[train_log["user_idx"][m]]
        ra = train_log["reward"][m]
        theta[a] = np.linalg.solve(Xa.T @ Xa + l2 * np.eye(d), Xa.T @ ra)
    return theta


def dr(log: dict, w: np.ndarray, X: np.ndarray, theta: np.ndarray,
       target_arms: np.ndarray, clip: float | None = None) -> float:
    ww = np.minimum(w, clip) if clip else w
    x_eval = X[log["user_idx"]]
    q_target = np.einsum("nd,nd->n", x_eval, theta[target_arms[log["user_idx"]]])
    q_logged = np.einsum("nd,nd->n", x_eval, theta[log["arm"]])
    return float(np.mean(q_target + ww * (log["reward"] - q_logged)))


def ess(w: np.ndarray) -> float:
    s = w.sum()
    return float(s * s / np.maximum((w * w).sum(), 1e-12))


def user_bootstrap_ci(estimate_fn, log: dict, n_users: int, n_boot: int = 1000,
                      seed: int = 42, alpha: float = 0.05) -> tuple[float, float]:
    """Cluster (user-level) bootstrap: resample USERS, keep all their rounds — rounds
    within a user share the same context/rewards, so row-level resampling would
    understate variance."""
    rng = np.random.default_rng(seed)
    rounds_by_user = [np.nonzero(log["user_idx"] == u)[0] for u in range(n_users)]
    vals = []
    for _ in range(n_boot):
        picked = rng.integers(0, n_users, n_users)
        idx = np.concatenate([rounds_by_user[u] for u in picked if len(rounds_by_user[u])])
        sub = {k: v[idx] for k, v in log.items()}
        vals.append(estimate_fn(sub))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def true_value(pre: dict, target_arms: np.ndarray) -> float:
    """Oracle truth: expected reward of the policy under uniform user sampling —
    computable ONLY because the small matrix prices every (user, arm) slate (A3)."""
    return float(pre["rewards"][np.arange(len(target_arms)), target_arms].mean())
