"""Phase 0 EDA — the artifacts that justify label decisions (plan §3.3):
tau sensitivity, the watch-ratio-vs-duration confound (the case for q_w),
distribution shapes, temporal span, gap-derived session structure.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from streamrank.config import load_config, processed_dir


def watch_ratio_hist(df: pl.DataFrame, out: Path, clip: float) -> None:
    w = df["watch_ratio"].clip(0, clip).to_numpy()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(w, bins=120)
    ax.set_xlabel(f"watch_ratio (clipped at {clip})")
    ax.set_ylabel("interactions")
    ax.set_title("Watch-ratio distribution")
    fig.tight_layout()
    fig.savefig(out / "watch_ratio_hist.png", dpi=120)
    plt.close(fig)


def duration_confound(df: pl.DataFrame, out: Path, clip: float) -> None:
    """Median + p90 watch_ratio per item-duration decile — the q_w justification."""
    item = df.group_by("item_id").agg(
        pl.col("video_duration").median().alias("dur"),
        pl.col("watch_ratio").clip(0, clip).median().alias("w_med_item"),
    )
    edges = np.quantile(item["dur"].to_numpy(), np.linspace(0, 1, 11)[1:-1])
    df2 = df.join(item.select("item_id", "dur"), on="item_id")
    df2 = df2.with_columns(pl.Series("decile", np.digitize(df2["dur"].to_numpy(), edges)))
    stats = (
        df2.with_columns(pl.col("watch_ratio").clip(0, clip).alias("w"))
        .group_by("decile")
        .agg(
            pl.col("w").median().alias("median"),
            pl.col("w").quantile(0.9).alias("p90"),
            pl.col("dur").median().alias("dur_ms"),  # KuaiRec durations are milliseconds
        )
        .sort("decile")
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(stats["decile"], stats["median"], marker="o", label="median watch_ratio")
    ax.plot(stats["decile"], stats["p90"], marker="s", label="p90 watch_ratio")
    ax.set_xlabel("item duration decile (0 = shortest)")
    ax.set_ylabel("watch_ratio")
    ax.set_title("Duration confound: watch_ratio vs item duration")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "watch_ratio_vs_duration.png", dpi=120)
    plt.close(fig)
    stats.write_csv(out / "duration_decile_stats.csv")


def tau_sensitivity(df: pl.DataFrame, out: Path, taus: list[float]) -> str:
    lines = ["| tau | positive rate | positives |", "|---|---|---|"]
    n = df.height
    for t in taus:
        pos = df.filter(pl.col("watch_ratio") >= t).height
        lines.append(f"| {t} | {pos / n:.4f} | {pos:,} |")
    return "\n".join(lines)


def temporal(df: pl.DataFrame, out: Path) -> tuple[str, str]:
    day = df.with_columns(
        pl.from_epoch("ts", time_unit="s").dt.date().alias("day")
    ).group_by("day").len().sort("day")
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(day["day"], day["len"])
    ax.set_ylabel("interactions/day")
    ax.set_title("Temporal volume")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out / "temporal_volume.png", dpi=120)
    plt.close(fig)
    return str(day["day"][0]), str(day["day"][-1])


def session_stats(df: pl.DataFrame, gap_minutes: int, sample_users: int, seed: int) -> str:
    users = df["user_id"].unique().to_numpy()
    rng = np.random.default_rng(seed)
    pick = set(rng.choice(users, size=min(sample_users, len(users)), replace=False).tolist())
    sub = df.filter(pl.col("user_id").is_in(pick)).sort(["user_id", "ts"])
    gap = gap_minutes * 60
    sub = sub.with_columns(
        (
            (pl.col("ts") - pl.col("ts").shift(1).over("user_id") > gap)
            | pl.col("ts").shift(1).over("user_id").is_null()
        )
        .cast(pl.Int32)
        .cum_sum()
        .over("user_id")
        .alias("session")
    )
    per_sess = sub.group_by(["user_id", "session"]).len()
    per_user = per_sess.group_by("user_id").len()
    return (
        f"- Derived sessions ({gap_minutes}-min inactivity gap; KuaiRec has no session ids; "
        f"sample of {len(pick)} users)\n"
        f"- sessions/user: median {per_user['len'].median():.0f}, "
        f"p90 {per_user['len'].quantile(0.9):.0f}\n"
        f"- events/session: median {per_sess['len'].median():.0f}, "
        f"p90 {per_sess['len'].quantile(0.9):.0f}\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/data.yaml")
    ap.add_argument("--out", default="artifacts/eda")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pl.read_parquet(processed_dir(cfg) / "interactions.parquet")
    clip = cfg["labels"]["watch_ratio_clip"]

    watch_ratio_hist(df, out, clip)
    duration_confound(df, out, clip)
    first_day, last_day = temporal(df, out)
    tau_md = tau_sensitivity(df, out, cfg["labels"]["tau_sensitivity"])
    sess_md = session_stats(df, cfg["eval"]["session_gap_minutes"], 1000, cfg["seed"])

    n_users, n_items = df["user_id"].n_unique(), df["item_id"].n_unique()
    density = df.height / (n_users * n_items)
    summary = f"""# Phase 0 EDA summary

- Interactions: **{df.height:,}** · users: {n_users:,} · items: {n_items:,} · density: {density:.4f}
- Temporal span: {first_day} → {last_day} (chronological split boundaries live in
  `data/processed/split_boundaries.json`)
- watch_ratio: mean {df["watch_ratio"].mean():.3f}, median {df["watch_ratio"].median():.3f}, \
p99 {df["watch_ratio"].quantile(0.99):.3f} (long tail ⇒ clip at {clip})

## τ sensitivity (label: engaged := watch_ratio ≥ τ)

{tau_md}

Decision: see `config/data.yaml` `labels.tau`. The chosen τ and this table ship together —
a label threshold without its sensitivity analysis is a hidden hyperparameter.

## Duration confound (justifies q_w quantile labels — plan §3.3)

See `watch_ratio_vs_duration.png` + `duration_decile_stats.csv`: shorter items get
systematically higher watch ratios, so raw watch_ratio as a target teaches
"recommend short videos". q_w normalizes within duration deciles.

## Session structure

{sess_md}
"""
    (out / "eda_summary.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
