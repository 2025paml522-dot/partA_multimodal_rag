"""Config loader. All modules read settings through load_config()."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=4)
def load_config(path: str | None = None) -> dict:
    cfg_path = Path(path or os.environ.get("MMRAG_CONFIG", ROOT / "config.yaml"))
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for k, v in cfg["paths"].items():
        p = Path(v)
        cfg["paths"][k] = str(p if p.is_absolute() else ROOT / p)
    for k in ("work_dir", "index_dir", "results_dir"):
        Path(cfg["paths"][k]).mkdir(parents=True, exist_ok=True)
    return cfg
