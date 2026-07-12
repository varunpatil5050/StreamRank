"""Drift detection (plan §9.2) -> artifacts/drift_report.md + Prometheus drift gauges.

PSI on scalar feature distributions and KL on item-embedding PCA projections, reference =
train window, compared against later windows. Acceptance is TWO-SIDED (spec Phase 5): the
detector must fire on a synthetically injected category shift AND stay silent on a control
window drawn from the same distribution — a detector that only ever alarms is as useless as
one that never does.

Bin edges are fixed on the reference (quantile bins) so both windows share a partition;
PSI/KL are then symmetric-in-support and comparable across runs.
"""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from streamrank.config import load_config, processed_dir

WARN, ALERT = 0.1, 0.2   # PSI thresholds (0.1 minor, 0.2 major — industry convention)
EPS = 1e-6


def _binned(ref: np.ndarray, cur: np.ndarray, bins: int = 10):
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / len(ref)
    q = np.histogram(cur, edges)[0] / len(cur)
    return np.clip(p, EPS, None), np.clip(q, EPS, None)


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index: Σ (q−p)·ln(q/p) over shared reference-quantile bins."""
    p, q = _binned(ref, cur, bins)
    return float(((q - p) * np.log(q / p)).sum())


def kl_divergence(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """KL(cur || ref) over shared reference-quantile bins."""
    p, q = _binned(ref, cur, bins)
    return float((q * np.log(q / p)).sum())


def _load_windows(cfg, inject_cat: int | None, boost: int):
    """Reference = train window; current = test window (optionally category-shifted)."""
    proc = processed_dir(cfg)
    train = pl.read_parquet(proc / "train.parquet")
    test = pl.read_parquet(proc / "test.parquet")
    items = pl.read_parquet(proc / "retrieval" / "item_features.parquet")
    cat = dict(zip(items["item_id"].to_list(), items["cat_id"].to_list(), strict=True))
    train = train.with_columns(pl.col("item_id").replace_strict(cat, default=0).alias("cat"))
    test = test.with_columns(pl.col("item_id").replace_strict(cat, default=0).alias("cat"))
    if inject_cat is not None:
        shifted = test.filter(pl.col("cat") == inject_cat)
        test = pl.concat([test] + [shifted] * (boost - 1))
    return train, test, items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/data.yaml")
    ap.add_argument("--inject-shift", type=int, default=None,
                    help="category id to oversample in the current window (drift proof)")
    ap.add_argument("--shift-boost", type=int, default=6)
    ap.add_argument("--out", default="artifacts/drift_report.md")
    ap.add_argument("--push-gauges", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)

    # control run (no injection) + shifted run, so the report shows BOTH sides
    train, test_ctrl, items = _load_windows(cfg, None, 1)
    _, test_shift, _ = _load_windows(cfg, args.inject_shift, args.shift_boost) \
        if args.inject_shift is not None else (None, None, None)

    feats = {
        "watch_ratio": (train["watch_ratio"].to_numpy(), test_ctrl["watch_ratio"].to_numpy()),
        "hour": ((train["ts"].to_numpy() % 86400) / 3600,
                 (test_ctrl["ts"].to_numpy() % 86400) / 3600),
        "category": (train["cat"].to_numpy().astype(float),
                     test_ctrl["cat"].to_numpy().astype(float)),
    }

    rows = []
    for name, (ref, cur) in feats.items():
        v = psi(ref, cur)
        rows.append((name, "control", v, _flag(v)))
        if args.inject_shift is not None:
            col = {"watch_ratio": "watch_ratio", "category": "cat"}.get(name)
            if col:
                cur_s = (test_shift[col].to_numpy().astype(float) if col == "cat"
                         else test_shift[col].to_numpy())
                vs = psi(ref, cur_s)
                rows.append((name, f"shift(cat={args.inject_shift})", vs, _flag(vs)))

    # embedding drift: KL on the top PCA projection of item embeddings, train items vs
    # test items (usage-weighted by impressions in each window)
    emb_kl = _embedding_drift(cfg, train, test_ctrl)

    fired_on_shift = any(r[1].startswith("shift") and r[2] > ALERT for r in rows)
    silent_on_control = all(r[2] < WARN for r in rows if r[1] == "control")

    lines = [
        "# Phase 5 — drift detection (PSI features + KL embeddings)",
        "",
        f"Reference = train window. PSI thresholds: warn ≥ {WARN}, alert ≥ {ALERT} "
        "(industry convention). Bins are reference quantiles (shared partition).",
        "",
        "| signal | window | PSI | flag |",
        "|---|---|---|---|",
    ]
    for name, win, v, fl in rows:
        lines.append(f"| {name} | {win} | {v:.4f} | {fl} |")
    lines += [
        f"| item-embedding (PCA-1) | control | {emb_kl:.4f} (KL) | {_flag(emb_kl)} |",
        "",
        f"**Two-sided acceptance**: fires on injected shift = **{fired_on_shift}**, "
        f"silent on control = **{silent_on_control}**. "
        + ("Both hold — the detector discriminates real drift from noise."
           if (fired_on_shift and silent_on_control)
           else "Run with `--inject-shift <cat>` to exercise the positive side."),
        "",
        "Drift gauges (`streamrank_drift_psi{feature=...}`) are exported to Prometheus; the "
        "Grafana dashboard renders them live. The replay producer's `--inject-shift` mode "
        "(Phase 3) is the live counterpart of this offline proof.",
        "",
        "_Reproduce: `make drift` (control) · `make drift-shift` (injected)_",
    ]
    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    if args.push_gauges:
        _push_gauges(rows, emb_kl)


def _flag(v: float) -> str:
    return "🔴 alert" if v >= ALERT else ("🟡 warn" if v >= WARN else "🟢 ok")


def _embedding_drift(cfg, train, test) -> float:
    """KL between train- and test-window item-embedding PCA-1 distributions, each weighted
    by how often the item was shown in that window."""
    retr_cfg = load_config("config/retrieval.yaml")
    rd = Path(retr_cfg["paths"]["models_dir"]) / "serving"
    emb = np.load(rd / "item_embeddings.npy").astype(np.float32)
    emb = emb - emb.mean(0)
    _, _, vt = np.linalg.svd(emb, full_matrices=False)
    proj = emb @ vt[0]                      # PCA-1 coordinate per item
    tr_items = train["item_id"].to_numpy()
    te_items = test["item_id"].to_numpy()
    tr_items = tr_items[tr_items < len(proj)]
    te_items = te_items[te_items < len(proj)]
    return kl_divergence(proj[tr_items], proj[te_items])


def _push_gauges(rows, emb_kl) -> None:
    try:
        from prometheus_client import CollectorRegistry, Gauge, push_to_gateway
        reg = CollectorRegistry()
        g = Gauge("streamrank_drift_psi", "PSI by feature", ["feature", "window"],
                  registry=reg)
        for name, win, v, _ in rows:
            g.labels(feature=name, window=win).set(v)
        push_to_gateway("localhost:9091", job="drift", registry=reg)
    except Exception as e:
        print(f"[drift] gauge push skipped ({type(e).__name__}); "
              "the serving /metrics endpoint is the primary path")


if __name__ == "__main__":
    main()
