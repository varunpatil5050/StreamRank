"""Config loading. Plain YAML — Hydra is deferred until sweeps start in Phase 1
(cut-and-justify: one flat config file is inspectable; sweep tooling earns its
complexity only when there are sweeps)."""

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path = "config/data.yaml") -> dict[str, Any]:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return cfg


def processed_dir(cfg: dict[str, Any]) -> Path:
    p = Path(cfg["paths"]["processed_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p
