"""LightGBM ranking baseline (plan §5.3, MASTER_SPEC rule 1: the mandatory comparator).

Trained on the same train impressions SeqRank sees, with the shared non-sequential
featurizer (tabular.py) — so any SeqRank win is attributable to sequence modeling, not to
extra features. Target = engaged (binary). Saved model + featurizer inputs are reused by the
benchmark and the serving funnel's baseline path.
"""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from streamrank.config import load_config, processed_dir
from streamrank.ranking.tabular import CATEGORICAL, FEATURE_COLS, featurize, to_matrix
from streamrank.tracking import tracking_run


def examples_frame(fdir: Path) -> pl.DataFrame:
    ex = np.load(fdir / "examples.npz")
    return pl.DataFrame({
        "user_id": ex["user"].astype(np.int64),
        "item_id": ex["item"].astype(np.int64),
        "ts": ex["ts"].astype(np.int64),
        "engaged": ex["engaged"].astype(np.int8),
    })


def val_frame(proc: Path) -> pl.DataFrame:
    return pl.read_parquet(proc / "val.parquet").select(
        "user_id", "item_id", "ts", "engaged"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/ranking.yaml")
    ap.add_argument("--data-config", default="config/data.yaml")
    ap.add_argument("--run-name", default="lgbm")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dcfg = load_config(args.data_config)
    fdir = Path(cfg["paths"]["features_dir"])
    proc = processed_dir(dcfg)

    item_table = pl.read_parquet(fdir / "item_table.parquet")
    user_table = pl.read_parquet(fdir / "user_table.parquet")
    aff = np.load(fdir / "cat_affinity.npy")

    train = featurize(examples_frame(fdir), item_table, user_table, aff)
    val = featurize(val_frame(proc), item_table, user_table, aff)

    Xtr, ytr = to_matrix(train), train["engaged"].to_numpy()
    Xva, yva = to_matrix(val), val["engaged"].to_numpy()
    cat_idx = [FEATURE_COLS.index(c) for c in CATEGORICAL]

    dtrain = lgb.Dataset(Xtr, label=ytr, categorical_feature=cat_idx,
                         feature_name=FEATURE_COLS)
    dval = lgb.Dataset(Xva, label=yva, reference=dtrain)
    params = {
        "objective": "binary", "metric": ["auc", "binary_logloss"],
        "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 200,
        "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
        "seed": cfg["seed"], "verbosity": -1,
    }
    with tracking_run(cfg["mlflow"]["tracking_uri"], cfg["mlflow"]["experiment"],
                      args.run_name) as (mlf, _):
        mlf.log_params({"variant": "lgbm", **params, "n_train": len(ytr),
                        "features": ",".join(FEATURE_COLS)})
        evals: dict = {}
        booster = lgb.train(
            params, dtrain, num_boost_round=500, valid_sets=[dtrain, dval],
            valid_names=["train", "val"],
            callbacks=[lgb.early_stopping(30), lgb.record_evaluation(evals),
                       lgb.log_evaluation(0)],
        )
        best_auc = booster.best_score["val"]["auc"]
        best_ll = booster.best_score["val"]["binary_logloss"]
        mlf.log_metrics({"val_auc": best_auc, "val_logloss": best_ll,
                         "best_iter": booster.best_iteration})

    run_dir = Path(cfg["paths"]["models_dir"]) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(run_dir / "model.txt"), num_iteration=booster.best_iteration)
    imp = dict(zip(FEATURE_COLS, booster.feature_importance("gain").tolist(), strict=True))
    (run_dir / "meta.json").write_text(json.dumps({
        "run": args.run_name, "val_auc": best_auc, "val_logloss": best_ll,
        "best_iteration": booster.best_iteration,
        "feature_importance_gain": dict(sorted(imp.items(), key=lambda x: -x[1])),
    }, indent=2))
    print(f"DONE lgbm: val AUC={best_auc:.4f} logloss={best_ll:.4f} "
          f"iters={booster.best_iteration} -> {run_dir}")


if __name__ == "__main__":
    main()
