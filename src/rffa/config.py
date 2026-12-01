"""Configuration: a YAML file plus command-line overrides (key.sub=value)."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT = REPO_ROOT / "configs" / "default.yaml"


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _set(cfg: dict, dotted: str, value: str) -> None:
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = yaml.safe_load(value)


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> dict:
    """Load configs/default.yaml, merge another YAML on top of it, then apply key=value overrides."""
    cfg = yaml.safe_load(open(DEFAULT, encoding="utf-8"))
    if path is not None and Path(path).resolve() != DEFAULT.resolve():
        cfg = _merge(cfg, yaml.safe_load(open(path, encoding="utf-8")) or {})
    _env_paths(cfg)
    for item in overrides or []:
        key, _, value = item.partition("=")
        _set(cfg, key.strip(), value.strip())
    return cfg


DRIVE_PROJECT = "/content/drive/MyDrive/rf_project"


def _env_paths(cfg: dict) -> None:
    """RFFA_DATA_DIR: folder that holds ManyTx.pkl.zip and eda_outputs/ (read only is enough).
    RFFA_OUT_DIR: a folder you can write to; the cache, runs and locked-test files go there.
    Both default to the project folder in your own Drive (MyDrive/rf_project)."""
    data = os.environ.get("RFFA_DATA_DIR")
    out = os.environ.get("RFFA_OUT_DIR")
    p = cfg["paths"]
    if data:
        for k in ("manytx_zip", "brisc_means"):
            if isinstance(p.get(k), str) and p[k].startswith(DRIVE_PROJECT):
                p[k] = data.rstrip("/") + p[k][len(DRIVE_PROJECT):]
    if out:
        for k in ("cache_dir", "out_dir", "lockbox_dir"):
            if isinstance(p.get(k), str) and p[k].startswith(DRIVE_PROJECT):
                p[k] = out.rstrip("/") + p[k][len(DRIVE_PROJECT):]


def config_hash(cfg: dict) -> str:
    """Short hash of a configuration, stored next to every result so a number can be traced to its settings."""
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def add_common_args(parser) -> None:
    parser.add_argument("--config", default=str(DEFAULT), help="YAML merged on top of configs/default.yaml")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override, e.g. training.crnn.epochs=4")
    parser.add_argument("--folds", type=int, nargs="*", default=None, help="folds to run (default: all)")
