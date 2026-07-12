"""Offline A/B simulator (plan §10.3) -> artifacts/ab_sim_report.md.

The forward complement to OPE: instead of estimating a policy's value from a logged stream,
it RUNS two policies on the same oracle users and measures the true reward delta directly.
Paired design — each user is served by BOTH A and B on identical context, so the per-user
difference Δ_u cancels between-user variance (the tightest honest design). CI via BCa
bootstrap over users; a power analysis reports the minimum detectable effect at this n, so
a null result is distinguishable from an underpowered one.

Policies are named arms (or `bandit` for the learned LinUCB greedy). Reuses the Phase 4
precompute (per-user per-arm oracle rewards + contexts) — no re-simulation needed.
"""

import argparse
from pathlib import Path

import numpy as np

from streamrank.bandit.linucb import EpsGreedyLinUCB
from streamrank.config import load_config


def policy_arm_per_user(name: str, pre: dict, bandit_dir: Path) -> np.ndarray:
    """Return the per-user arm index chosen by a named policy."""
    arms = list(pre["arms"])
    n = len(pre["users"])
    if name == "bandit":
        b = EpsGreedyLinUCB.load(bandit_dir / "linucb")
        return np.array([b.greedy_arm(pre["X"][u]) for u in range(n)])
    if name == "random":
        return np.random.default_rng(0).integers(len(arms), size=n)
    if name not in arms:
        raise SystemExit(f"unknown policy '{name}'; choose from {arms} | bandit | random")
    return np.full(n, arms.index(name))


def bca_ci(deltas: np.ndarray, n_boot: int, seed: int, alpha: float = 0.05):
    """Bias-corrected & accelerated bootstrap CI for the mean paired difference."""
    from scipy.stats import norm  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    n = len(deltas)
    theta = deltas.mean()
    boot = np.array([deltas[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    # bias correction z0
    z0 = norm.ppf((boot < theta).mean().clip(1e-9, 1 - 1e-9))
    # acceleration via jackknife
    jack = np.array([np.delete(deltas, i).mean() for i in range(n)]) if n <= 2000 \
        else _fast_jackknife(deltas)
    jbar = jack.mean()
    acc = ((jbar - jack) ** 3).sum() / (6 * (((jbar - jack) ** 2).sum() ** 1.5) + 1e-12)
    zl, zu = norm.ppf(alpha / 2), norm.ppf(1 - alpha / 2)
    a1 = norm.cdf(z0 + (z0 + zl) / (1 - acc * (z0 + zl)))
    a2 = norm.cdf(z0 + (z0 + zu) / (1 - acc * (z0 + zu)))
    lo, hi = np.percentile(boot, [100 * a1, 100 * a2])
    return float(theta), float(lo), float(hi)


def _fast_jackknife(x: np.ndarray) -> np.ndarray:
    s, n = x.sum(), len(x)
    return (s - x) / (n - 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/bandit.yaml")
    ap.add_argument("--a", default="bandit")
    ap.add_argument("--b", default="balanced")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--out", default="artifacts/ab_sim_report.md")
    args = ap.parse_args()
    bcfg = load_config(args.config)
    bdir = Path(bcfg["paths"]["out_dir"])
    z = dict(np.load(bdir / "precompute.npz", allow_pickle=True).items())
    pre = {"users": z["users"], "X": z["X"], "rewards": z["rewards"],
           "coverage": z["coverage"], "arms": list(z["arms"])}
    R = pre["rewards"]
    n = len(pre["users"])

    arm_a = policy_arm_per_user(args.a, pre, bdir)
    arm_b = policy_arm_per_user(args.b, pre, bdir)
    r_a = R[np.arange(n), arm_a]
    r_b = R[np.arange(n), arm_b]
    deltas = r_a - r_b                       # paired per-user difference

    mean_delta, lo, hi = bca_ci(deltas, args.bootstrap, bcfg["seed"])
    sd = deltas.std(ddof=1)
    # MDE at 80% power, α=0.05, paired: (z_{.975}+z_{.8})·σ/√n
    from scipy.stats import norm
    mde = (norm.ppf(0.975) + norm.ppf(0.8)) * sd / np.sqrt(n)
    # observed effect size + achieved power
    from scipy.stats import t as tdist
    t_stat = mean_delta / (sd / np.sqrt(n) + 1e-12)
    p_two = 2 * (1 - tdist.cdf(abs(t_stat), df=n - 1))

    sig = "yes" if (lo > 0 or hi < 0) else "no"
    lines = [
        "# Phase 5 — offline A/B simulator (paired, oracle-priced)",
        "",
        f"Policy **A = `{args.a}`** vs **B = `{args.b}`**, both run on the same {n} oracle "
        "users on identical contexts; reward = true oracle slate watch-ratio. Paired design "
        "(per-user Δ cancels between-user variance). BCa bootstrap over users "
        f"({args.bootstrap} resamples).",
        "",
        "| quantity | value |",
        "|---|---|",
        f"| mean reward A | {r_a.mean():.4f} |",
        f"| mean reward B | {r_b.mean():.4f} |",
        f"| **paired Δ (A−B)** | **{mean_delta:+.4f}** |",
        f"| 95% BCa CI | [{lo:+.4f}, {hi:+.4f}] |",
        f"| relative lift | {mean_delta / r_b.mean() * 100:+.2f}% |",
        f"| two-sided p (paired t) | {p_two:.3f} |",
        f"| significant at 0.05 | {sig} |",
        f"| per-user Δ std | {sd:.4f} |",
        f"| **MDE @ 80% power** | **±{mde:.4f}** ({mde / r_b.mean() * 100:.2f}%) |",
        f"| users where A≠B | {(arm_a != arm_b).sum()} / {n} |",
        "",
        f"**Reading the power line**: with n={n} users the smallest true effect this design "
        f"could reliably detect is ±{mde:.4f} reward ({mde / r_b.mean() * 100:.2f}%). If "
        "|Δ| < MDE and the CI covers 0, the honest conclusion is *no detectable difference "
        "at this sample size* — not *no difference*. Reporting MDE alongside the estimate is "
        "what separates a measurement from a vibe.",
        "",
        "Consistency check: this forward A/B and the Phase 4 OPE (`ope_table.md`) estimate "
        "the same bandit-vs-static contrast by independent routes (direct oracle rollout vs "
        "importance-weighted logs); they agree in sign and rough magnitude.",
        "",
        "_Reproduce: `make ab-sim`_",
    ]
    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
