"""Drift-triggered retraining with a validation gate (MASTER_SPEC Phase 7b — the honest
"autonomous ops") -> artifacts/retrain_gate.md + models/ranking/registry.json.

Pipeline: drift check (Phase 5 detector) -> if alert, retrain the ranker on the FRESHER
window (train+val, fixed budget, no early-stop leakage) -> evaluate challenger vs incumbent
ONE time on the untouched test window (same oracle-candidates protocol as
ranking_benchmark.md, so numbers are comparable) -> register the challenger ONLY if it beats
the incumbent on BOTH gate metrics (NDCG@10 and AUC) -> registry entry + before/after table.

No LLM anywhere in the loop — the gate is a measured comparison, which is the point
(MASTER_SPEC rule 5). Rejection is a SUCCESS state: the gate protecting the incumbent from
a worse challenger is the system working.
"""

from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl

from streamrank.config import load_config, processed_dir


def gate_decision(incumbent: dict, challenger: dict,
                  metrics: tuple[str, ...] = ("NDCG@10", "AUC")) -> tuple[bool, dict]:
    """Challenger registers iff it strictly beats the incumbent on EVERY gate metric.
    Strict-and is deliberately conservative: a regression on either engagement ordering
    (NDCG) or calibration-ish separability (AUC) blocks promotion."""
    deltas = {m: challenger[m] - incumbent[m] for m in metrics}
    return all(d > 0 for d in deltas.values()), deltas


def evaluate_on_test(run_name: str) -> dict:
    """Oracle-candidates test eval, identical protocol to ranking_benchmark.md."""
    from streamrank.eval.ranking import (
        ItemSide,
        cfg_n_items,
        eligible_oracle_users,
        imps_dict,
        load_seqrank,
        per_user_metrics,
        score_impressions,
    )
    from streamrank.ranking.train_seqrank import device

    cfg = load_config("config/ranking.yaml")
    dcfg = load_config("config/data.yaml")
    dev = device()
    fdir = Path(cfg["paths"]["features_dir"])
    seqs = dict(np.load(fdir / "sequences.npz").items())
    item_table = pl.read_parquet(fdir / "item_table.parquet")
    aff = np.load(fdir / "cat_affinity.npy")
    test = pl.read_parquet(processed_dir(dcfg) / "test.parquet")
    sub = eligible_oracle_users(test, cfg["eval"]["min_impressions"],
                                cfg["eval"]["cap_per_user"], cfg["seed"])
    imps = imps_dict(sub)
    item_side = ItemSide(item_table, cfg_n_items(item_table), dev)
    model, meta = load_seqrank(Path(cfg["paths"]["models_dir"]) / run_name, cfg, dev)
    alpha, beta = meta.get("alpha_beta", [1.0, 0.0])
    el, ql = score_impressions(model, seqs, "full", imps, item_side, aff, cfg, dev)
    p = 1 / (1 + np.exp(-el))
    return per_user_metrics(sub, alpha * p)  # beta=0 fusion, same as benchmark


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--incumbent", default="main_mixneg")
    ap.add_argument("--challenger-name", default=None)
    ap.add_argument("--inject-shift", type=int, default=8,
                    help="category to shift for the drift TRIGGER demonstration (the "
                         "detector's validity was proven two-sided in Phase 5)")
    ap.add_argument("--epochs", type=int, default=2,
                    help="fixed retrain budget = the incumbent's converged pass count")
    ap.add_argument("--skip-train", action="store_true",
                    help="reuse an existing challenger run dir (idempotent re-gate)")
    ap.add_argument("--out", default="artifacts/retrain_gate.md")
    args = ap.parse_args()
    stamp = datetime.datetime.now().strftime("%Y%m%d")
    challenger = args.challenger_name or f"retrain_{stamp}"
    models_dir = Path(load_config("config/ranking.yaml")["paths"]["models_dir"])

    # ---- 1. drift trigger (Phase 5 detector, injected-shift demonstration path) ----
    from streamrank.eval.drift import ALERT, psi
    dcfg = load_config("config/data.yaml")
    proc = processed_dir(dcfg)
    train = pl.read_parquet(proc / "train.parquet")
    test = pl.read_parquet(proc / "test.parquet")
    items = pl.read_parquet(proc / "retrieval" / "item_features.parquet")
    cat_map = dict(zip(items["item_id"].to_list(), items["cat_id"].to_list(), strict=True))
    t_cat = train["item_id"].to_numpy()
    c_cat = test["item_id"].to_numpy()
    t_cats = np.array([cat_map.get(int(i), 0) for i in t_cat], dtype=float)
    c_cats = np.array([cat_map.get(int(i), 0) for i in c_cat], dtype=float)
    psi_control = psi(t_cats, c_cats)
    boosted = np.concatenate([c_cats] + [c_cats[c_cats == args.inject_shift]] * 5)
    psi_shift = psi(t_cats, boosted)
    triggered = psi_shift >= ALERT
    print(f"drift: control PSI={psi_control:.4f}, injected PSI={psi_shift:.4f} "
          f"(alert>={ALERT}) -> trigger={triggered}")
    if not triggered:
        raise SystemExit("drift did not trigger; nothing to do")

    # ---- 2. retrain on the fresher window (fixed budget) ----
    if not args.skip_train and not (models_dir / challenger / "model.pt").exists():
        cmd = [sys.executable, "-m", "streamrank.ranking.train_seqrank",
               "--run-name", challenger, "--window", "trainval",
               "--fixed-epochs", str(args.epochs), "--mixed-negatives", "0.25"]
        print("retraining:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)

    # ---- 3. one-shot gate eval on the untouched test window ----
    inc = evaluate_on_test(args.incumbent)
    cha = evaluate_on_test(challenger)
    register, deltas = gate_decision(inc, cha)

    # ---- 4. registry ----
    registry_path = models_dir / "registry.json"
    registry = json.loads(registry_path.read_text()) if registry_path.exists() else []
    entry = {
        "ts": datetime.datetime.now().isoformat(timespec="seconds"),
        "trigger": {"kind": "drift-psi-injected", "control": round(psi_control, 4),
                    "alerted": round(psi_shift, 4), "threshold": ALERT},
        "incumbent": {"run": args.incumbent,
                      **{k: round(v, 4) for k, v in inc.items()}},
        "challenger": {"run": challenger, "window": "trainval",
                       "fixed_epochs": args.epochs,
                       **{k: round(v, 4) for k, v in cha.items()}},
        "gate": {m: round(d, 4) for m, d in deltas.items()},
        "decision": "REGISTERED" if register else "REJECTED",
    }
    registry.append(entry)
    registry_path.write_text(json.dumps(registry, indent=2))
    if register:
        (models_dir / "SERVING").write_text(challenger + "\n")  # CD reads this pointer

    # ---- 5. before/after artifact ----
    rows = "\n".join(
        f"| {m} | {inc[m]:.4f} | {cha[m]:.4f} | {deltas.get(m, cha[m] - inc[m]):+.4f} |"
        for m in ("AUC", "NDCG@10", "wNDCG@10", "MRR@10"))
    decision_txt = (
        "**REGISTERED** — challenger beats the incumbent on both gate metrics; the "
        "serving pointer (`models/ranking/SERVING`) now names it."
        if register else
        "**REJECTED** — the challenger did not beat the incumbent on every gate metric, "
        "so the incumbent keeps serving. This is the gate WORKING: an unvalidated "
        "auto-retrain would have shipped a regression."
    )
    Path(args.out).write_text(f"""# Phase 7 — drift-triggered retrain with validation gate

Trigger: category-shift PSI **{psi_shift:.3f}** ≥ alert {ALERT} (control window
{psi_control:.4f} — quiet; detector validity proven two-sided in Phase 5). Retrain =
same architecture/config on the FRESHER train+val window, fixed {args.epochs}-pass budget
(no early-stop: val is inside the window, and touching test would leak the gate).
Gate = one-shot eval on the untouched test window, oracle-candidates protocol identical
to `ranking_benchmark.md`. Challenger registers only if it beats the incumbent on BOTH
NDCG@10 and AUC.

| metric | incumbent `{args.incumbent}` | challenger `{challenger}` | Δ |
|---|---|---|---|
{rows}

{decision_txt}

Registry: `models/ranking/registry.json` (append-only decision log). No LLM in the loop —
the gate is a measured comparison (MASTER_SPEC rule 5).

_Reproduce: `make retrain-gate`_
""")
    print(Path(args.out).read_text())


if __name__ == "__main__":
    main()
