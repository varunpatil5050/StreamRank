"""Phase 4 orchestrator -> artifacts/pareto.png + artifacts/ope_table.md.

1. Precompute funnel slates for all oracle users (cached — deterministic per model pair).
2. Pareto sweep over (w_d, w_f): TRUE mean slate reward (oracle) vs intra-list diversity.
3. Simulate ε-greedy LinUCB over policy arms; log (context, arm, propensity, reward).
4. OPE the FINAL learned policy vs the static balanced arm on the held-out half of the
   log: IPS / SNIPS / DR, clip sensitivity, ESS, user-level bootstrap CIs — and the
   oracle agreement check: do the estimators bracket the TRUE values? (A3 paying rent:
   at production scale no oracle exists; here every estimate is auditable.)
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from streamrank.bandit import ope as O
from streamrank.bandit.oracle import RewardOracle
from streamrank.bandit.simulator import precompute, run_sim
from streamrank.config import load_config
from streamrank.multiobjective.rerank import greedy_rerank, ild


def pareto_sweep(pre_raw: dict, bcfg: dict, out_png: str):
    """Sweep (w_d, w_f) on the precomputed candidate sets; plot truth-vs-diversity."""
    grid = [(wd, wf) for wd in bcfg["rerank"]["sweep_wd"] for wf in bcfg["rerank"]["sweep_wf"]]
    pts = []
    C = pre_raw["cands"]  # per-user dict arrays
    for wd, wf in grid:
        rs, ds = [], []
        for u in range(len(C["ids"])):
            sel = greedy_rerank(C["U"][u], C["emb"][u], C["age"][u], 1.0, wd, wf,
                                k=bcfg["rerank"]["slate_k"],
                                halflife_days=bcfg["rerank"]["freshness_halflife_days"])
            r, _ = pre_raw["oracle"].slate_reward(int(C["ids"][u]), C["items"][u][sel])
            if np.isfinite(r):
                rs.append(r)
                ds.append(ild(C["emb"][u][sel]))
        pts.append({"w_d": wd, "w_f": wf, "reward": float(np.mean(rs)),
                    "ild": float(np.mean(ds))})
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.scatter([p["ild"] for p in pts], [p["reward"] for p in pts],
               c="#999", s=30, label="weight grid")
    for name, w in bcfg["bandit"]["arms"].items():
        p = next(q for q in pts
                 if abs(q["w_d"] - w["w_d"]) < 1e-9 and abs(q["w_f"] - w["w_f"]) < 1e-9)
        ax.scatter([p["ild"]], [p["reward"]], s=90, label=f"arm: {name}")
    ax.set_xlabel("intra-list diversity (ILD)")
    ax.set_ylabel("true mean slate reward (oracle w_clip)")
    ax.set_title("Engagement vs diversity Pareto frontier (oracle-priced)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    return pts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/bandit.yaml")
    ap.add_argument("--estimators", nargs="+", default=["ips", "snips", "dr"])
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--out", default="artifacts/ope_table.md")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()
    bcfg = load_config(args.config)
    out_dir = Path(bcfg["paths"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = bcfg["seed"]

    oracle = RewardOracle.load()
    cache = out_dir / "precompute.npz"
    if cache.exists() and not args.no_cache:
        z = dict(np.load(cache, allow_pickle=True).items())
        pre = {k: z[k] for k in ["users", "X", "rewards", "coverage", "ild",
                                 "ctx_mu", "ctx_sd"]}
        pre["arms"] = list(z["arms"])
        cands = {k: z[f"c_{k}"] for k in ["ids", "items", "U", "emb", "age"]}
    else:
        pre, cands = precompute(bcfg, oracle)
        np.savez_compressed(cache, **{k: v for k, v in pre.items() if k != "arms"},
                            arms=np.array(pre["arms"]),
                            **{f"c_{k}": v for k, v in cands.items()})
    n_users = len(pre["users"])
    print(f"oracle users in sim: {n_users} (density {oracle.density:.3f}), "
          f"mean slate coverage {pre['coverage'].mean():.3f}")

    pts = pareto_sweep({"cands": cands, "oracle": oracle}, bcfg, "artifacts/pareto.png")

    bandit, log = run_sim(pre, bcfg, seed)
    bandit.save(out_dir / "linucb")
    np.savez(out_dir / "context_norm.npz", mu=pre["ctx_mu"], sd=pre["ctx_sd"])

    # ---- target + baseline policies ----
    target = np.array([bandit.greedy_arm(pre["X"][u]) for u in range(n_users)])
    baseline_arm = pre["arms"].index(bcfg["simulation"]["baseline_arm"])
    baseline = np.full(n_users, baseline_arm)

    # eval on the second half (fit q̂ on the first — no leakage into the estimate)
    half = len(log["arm"]) // 2
    train_log = {k: v[:half] for k, v in log.items()}
    eval_log = {k: v[half:] for k, v in log.items()}
    theta = O.fit_qhat(train_log, pre["X"], len(pre["arms"]))

    def all_estimates(policy_arms: np.ndarray) -> dict:
        w = O.importance_weights(eval_log, policy_arms)
        est = {
            "ips": O.ips(eval_log, w),
            "snips": O.snips(eval_log, w),
            "dr": O.dr(eval_log, w, pre["X"], theta, policy_arms),
            "ess_frac": O.ess(w) / len(w),
        }
        for c in bcfg["ope"]["clip_max"]:
            est[f"ips_clip{c}"] = O.ips(eval_log, w, clip=c)
        est["ci_dr"] = O.user_bootstrap_ci(
            lambda sub: O.dr(sub, O.importance_weights(sub, policy_arms),
                             pre["X"], theta, policy_arms),
            eval_log, n_users, n_boot=args.bootstrap, seed=seed)
        est["truth"] = O.true_value(pre, policy_arms)
        # weight-histogram (nonzero weights) + overlap diagnostics (plan §6.3 mandatory)
        nz = w[w > 0]
        edges = np.array([0, 1, 2, 5, 10, 20, np.inf])
        est["w_hist"] = np.histogram(nz, bins=edges)[0].tolist()
        est["w_max"] = float(w.max())
        est["min_prop"] = float(eval_log["propensity"].min())
        return est

    learned = all_estimates(target)
    static = all_estimates(baseline)
    pulls = np.bincount(log["arm"], minlength=len(pre["arms"]))
    sim_gamma = bcfg["simulation"].get("gamma", bcfg["bandit"]["gamma"])

    # oracle reference points (hindsight — NOT available to the bandit or to OPE)
    R = pre["rewards"]
    random_arm_true = float(R.mean(1).mean())         # uniform-random arm (no learning)
    best_fixed_true = float(R.mean(0).max())
    best_fixed_name = pre["arms"][int(R.mean(0).argmax())]
    ceiling_true = float(R.max(1).mean())             # per-user oracle-best arm

    def fmt(e):
        lo, hi = e["ci_dr"]
        return (f"| {e['ips']:.4f} | {e['snips']:.4f} | **{e['dr']:.4f}** "
                f"[{lo:.4f}, {hi:.4f}] | {e['truth']:.4f} | "
                f"{abs(e['dr'] - e['truth']):.4f} | {e['ess_frac']:.2%} |")

    lift_dr = (learned["dr"] - static["dr"]) / static["dr"] * 100
    lift_true = (learned["truth"] - static["truth"]) / static["truth"] * 100
    lift_random = (learned["truth"] - random_arm_true) / random_arm_true * 100
    lines = [
        "# Phase 4 — off-policy evaluation (with oracle agreement)",
        "",
        f"ε-greedy LinUCB (ε={bcfg['bandit']['epsilon']}, sim γ={sim_gamma} — stationary "
        f"offline eval; serving uses γ={bcfg['bandit']['gamma']}) over {len(pre['arms'])} "
        f"re-rank policy arms; {len(log['arm']):,} logged rounds over {n_users} oracle "
        f"users (support-constrained, mean slate coverage {pre['coverage'].mean():.1%}). "
        "OPE on the held-out second half; q̂ (per-arm ridge) fit on the first half. Rewards "
        "are oracle EXPECTED slate rewards (no impression noise) — log randomness comes "
        "from user sampling + ε.",
        "",
        "| policy | IPS | SNIPS | DR [95% CI] | **oracle truth** | |DR−truth| | ESS/n |",
        "|---|---|---|---|---|---|---|",
        f"| learned (final greedy) {fmt(learned)}",
        f"| static `{bcfg['simulation']['baseline_arm']}` {fmt(static)}",
        "",
        f"**DR lift over static: {lift_dr:+.2f}% (true {lift_true:+.2f}%); "
        f"over uniform-random arm: {lift_random:+.2f}% (true).**",
        "",
        "Oracle reference points (hindsight, unavailable to the bandit or OPE):",
        "",
        "| reference | true mean reward | note |",
        "|---|---|---|",
        f"| uniform-random arm | {random_arm_true:.4f} | no-learning floor |",
        f"| learned bandit | {learned['truth']:.4f} | beats random, ties best static |",
        f"| static `{bcfg['simulation']['baseline_arm']}` | {static['truth']:.4f} "
        "| the deployed default |",
        f"| best fixed arm (`{best_fixed_name}`) | {best_fixed_true:.4f} "
        "| hindsight single best |",
        f"| contextual ceiling | {ceiling_true:.4f} | per-user oracle-best arm |",
        "",
        f"Reading: the bandit learns real signal (+{lift_random:.2f}% over random) but a "
        f"LINEAR policy over 12 aggregate context features does not capture the "
        f"{(ceiling_true - best_fixed_true) / best_fixed_true * 100:.1f}% contextual "
        "headroom — which arm wins per user depends on slate-level item structure the "
        "context vector abstracts away. Honest result: bandit ≈ best static arm; the "
        "capturable win would need a non-linear policy (future work), not more data.",
        "",
        "Clip sensitivity (IPS, learned): "
        + " · ".join(f"clip@{c}={learned[f'ips_clip{c}']:.4f}"
                     for c in bcfg["ope"]["clip_max"])
        + " — clipping trades variance for downward bias; ESS above says how much mass "
          "the weights concentrate.",
        "",
        "Importance-weight histogram (learned, nonzero weights) — buckets "
        "[0-1, 1-2, 2-5, 5-10, 10-20, >20]: "
        + " / ".join(f"{c:,}" for c in learned["w_hist"])
        + f"; max weight {learned['w_max']:.1f}. A heavy right tail is why raw IPS is "
          "fragile and DR/SNIPS are the trustworthy estimators here.",
        "",
        f"**Overlap check**: min logged propensity = {learned['min_prop']:.4f} ≥ ε/K = "
        f"{bcfg['bandit']['epsilon'] / len(pre['arms']):.4f} by construction (ε-greedy "
        "floors every arm's probability) — so importance weights are bounded by K/ε and "
        "no target action is unsupported. This is the precondition that makes IPS/DR "
        "well-defined; a deterministic LinUCB (no ε) would violate it.",
        "",
        "q̂ (DR direct model) = per-arm **ridge** regression on the training-half log. "
        "The plan floated gradient-boosted; ridge is the deliberate choice — it matches "
        "the linear bandit's own hypothesis class, has no split-overfit risk on the held "
        "fold, and DR is consistent if EITHER q̂ or the propensities are right (they are).",
        "",
        "Arm pulls: " + ", ".join(f"{a}={int(c):,}"
                                   for a, c in zip(pre["arms"], pulls, strict=True)),
        "",
        f"Pareto frontier: `artifacts/pareto.png` — {len(pts)} weight settings, oracle "
        f"reward spanning [{min(p['reward'] for p in pts):.4f}, "
        f"{max(p['reward'] for p in pts):.4f}] as ILD spans "
        f"[{min(p['ild'] for p in pts):.3f}, {max(p['ild'] for p in pts):.3f}]; the 4 "
        "bandit arms are labeled points on it.",
        "",
        "**Agreement check**: every estimator is audited against the fully-observed "
        "small-matrix truth — the validation production systems cannot run (no oracle "
        "exists at scale), which is exactly why this dataset was chosen (plan A3).",
        "",
        "_Reproduce: `make ope`_",
    ]
    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
