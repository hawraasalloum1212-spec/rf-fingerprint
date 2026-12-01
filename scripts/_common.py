"""Shared start-up for the scripts: import path, configuration, dataset, logger."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rffa.config import add_common_args, config_hash, load_config  # noqa: E402
from rffa.data import load_dataset  # noqa: E402
from rffa.pipeline import Logger, out_dir  # noqa: E402


def setup(description: str, extra=None):
    ap = argparse.ArgumentParser(description=description)
    add_common_args(ap)
    if extra:
        extra(ap)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    name = Path(sys.argv[0]).stem
    log = Logger(out_dir(cfg) / "logs" / f"{name}.log")
    log(f"{name} | config {Path(args.config).name} | hash {config_hash(cfg)} | overrides {args.set}")
    return args, cfg, log


def dataset(cfg, need_hw=True):
    local = cfg["paths"].get("local_dir")
    return load_dataset(cfg["paths"]["cache_dir"], local, need_hw=need_hw)


def folds_of(args, cfg):
    return list(range(cfg["protocol"]["n_folds"])) if args.folds is None else args.folds
