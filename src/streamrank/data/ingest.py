"""KuaiRec ingest: raw CSVs -> normalized parquet + SHA-256 manifest (plan §3.1–§3.2).

Normalization: video_id -> item_id; rows with null/non-positive timestamps dropped
(counted and reported — silent drops are how eval sets rot); watch_ratio recomputed
from play/video duration when null and duration is positive.
"""

import argparse
import hashlib
import json
from pathlib import Path

import polars as pl

from streamrank.config import load_config, processed_dir

CORE_COLS = ["user_id", "item_id", "play_duration", "video_duration", "ts", "watch_ratio"]


def find_raw_dir(configured: str | Path) -> Path:
    p = Path(configured)
    if (p / "big_matrix.csv").exists():
        return p
    hits = list(Path("data/raw").rglob("big_matrix.csv"))
    if not hits:
        raise FileNotFoundError(
            "big_matrix.csv not found under data/raw — download KuaiRec first (make download)."
        )
    return hits[0].parent


def normalize_interactions(path: Path, require_ts: bool = True) -> tuple[pl.DataFrame, dict]:
    """`require_ts=False` for the small matrix: it serves as the (user, item) -> watch_ratio
    reward oracle (plan A3), where timestamps are irrelevant — filtering on them would
    silently shrink oracle coverage (~3.9% of rows have null ts in KuaiRec 2.0)."""
    df = pl.read_csv(
        path,
        columns=["user_id", "video_id", "play_duration", "video_duration",
                 "timestamp", "watch_ratio"],
        schema_overrides={
            "user_id": pl.Int64, "video_id": pl.Int64,
            "play_duration": pl.Float64, "video_duration": pl.Float64,
            "timestamp": pl.Float64, "watch_ratio": pl.Float64,
        },
    ).rename({"video_id": "item_id"})
    n_raw = df.height
    if require_ts:
        df = df.filter(pl.col("timestamp").is_not_null() & (pl.col("timestamp") > 0))
    n_ts_dropped = n_raw - df.height
    df = df.with_columns(
        pl.when(pl.col("watch_ratio").is_null() & (pl.col("video_duration") > 0))
        .then(pl.col("play_duration") / pl.col("video_duration"))
        .otherwise(pl.col("watch_ratio"))
        .alias("watch_ratio")
    )
    n_before = df.height
    df = df.filter(pl.col("watch_ratio").is_not_null() & (pl.col("watch_ratio") >= 0))
    stats = {
        "rows_raw": n_raw,
        "rows_dropped_bad_ts": n_ts_dropped,
        "rows_dropped_bad_watch_ratio": n_before - df.height,
        "rows_kept": df.height,
    }
    df = (
        df.with_columns(pl.col("timestamp").cast(pl.Int64).alias("ts"))
        .select(CORE_COLS)
        .sort("ts", nulls_last=True)
    )
    return df, stats


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while blk := f.read(chunk):
            h.update(blk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/data.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    raw = find_raw_dir(cfg["paths"]["raw_dir"])
    out = processed_dir(cfg)

    report: dict = {"raw_dir": str(raw), "files": {}}

    big, big_stats = normalize_interactions(raw / "big_matrix.csv")
    big.write_parquet(out / "interactions.parquet")
    report["files"]["interactions.parquet"] = big_stats

    small, small_stats = normalize_interactions(raw / "small_matrix.csv", require_ts=False)
    small.write_parquet(out / "small_matrix.parquet")
    report["files"]["small_matrix.parquet"] = small_stats

    # Side tables (best-effort; consumed from Phase 1 on).
    for name in ["item_categories.csv", "item_daily_features.csv", "user_features.csv"]:
        src = raw / name
        if src.exists():
            dst = out / (src.stem + ".parquet")
            pl.read_csv(src, infer_schema_length=10_000).write_parquet(dst)
            n = pl.scan_parquet(dst).select(pl.len()).collect().item()
            report["files"][dst.name] = {"rows_kept": n}

    manifest = {
        "raw": {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size}
                for p in sorted(raw.glob("*.csv"))},
        "processed": {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size}
                      for p in sorted(out.glob("*.parquet"))},
        "ingest_report": report,
    }
    Path(cfg["paths"]["manifest"]).write_text(json.dumps(manifest, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
