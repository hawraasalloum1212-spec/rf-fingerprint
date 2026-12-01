"""Per-fold orchestration: networks (trained once, then cached), embeddings, back-ends, systems, quality masks."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .backend import Family, NetView, System, fit_plda
from .io import save_json
from .protocol import Fold, build_fold, fold_summary, query_pool
from .quality import QualityCheck
from .train import Encoder, fit_hw_normalizer, get_device, train_crnn, train_oracle, train_spec


def out_dir(cfg) -> Path:
    p = Path(cfg["paths"]["out_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p


class Logger:
    def __init__(self, path: Path | None = None):
        self.path = path
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg: str):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


def ref_all(fold: Fold) -> np.ndarray:
    return np.sort(np.concatenate([v for v in fold.plan.ref_by_rx.values() if len(v)]))


# ---------------------------------------------------------------------- networks
def get_encoders(ds, cfg, fold: Fold, kinds=("crnn", "spec"), tag: str = "", log=print, train_cfg=None) -> dict:
    """Load the fold's trained networks from out_dir/models, or train them (and save) if they are missing."""
    cfg_t = train_cfg or cfg
    dev = get_device(cfg)
    mdir = out_dir(cfg) / "models" / f"fold{fold.k}"
    hw_norm = fit_hw_normalizer(ds, ref_all(fold)) if ds.hw is not None else None
    out = {}
    for kind in kinds:
        seeds = cfg["training"]["seeds"] if kind != "oracle" else [0]
        out[kind] = []
        for s in seeds:
            path = mdir / f"{kind}{tag}_s{s}.pt"
            if path.exists():
                out[kind].append(Encoder.load(path, dev))
                log(f"fold {fold.k}: loaded {path.name}")
                continue
            t0 = time.time()
            if kind == "crnn":
                ref_val = np.sort(np.concatenate([v[:300] for v in fold.plan.ref_by_rx.values() if len(v)]))
                e1 = train_crnn(ds, fold.fit_idx, fold.fit_devs, cfg_t, seed=1000 * s, hw_norm=hw_norm, val=fold.val, ref_idx=ref_val,
                                tag=f"fold{fold.k} crnn{tag} s{s} stage1", log=log)
                enc = e1
                if cfg_t["training"]["crnn"]["refit"]:
                    enc = train_crnn(ds, fold.train_idx, fold.train_devs, cfg_t, seed=1000 * s, hw_norm=hw_norm,
                                     stop_at=e1.meta["best_epoch"], tag=f"fold{fold.k} crnn{tag} s{s} final", log=log)
                    enc.meta["stage1"] = {k: e1.meta[k] for k in ("best_epoch", "best_val_eer", "history")}
            elif kind == "spec":
                enc = train_spec(ds, fold.train_idx, fold.train_devs, cfg_t, seed=1000 * s, tag=f"fold{fold.k} spec{tag} s{s}", log=log)
            elif kind == "oracle":
                enc = train_oracle(ds, fold.train_idx, fold.train_devs, cfg_t, seed=1000 * s, tag=f"fold{fold.k} oracle s{s}", log=log)
            else:
                raise ValueError(kind)
            enc.meta["train_secs"] = time.time() - t0
            enc.save(path)
            out[kind].append(enc)
    return out


def needed_packets(ds, fold: Fold) -> np.ndarray:
    """Every packet any trial, template, calibration or back-end of this fold can touch."""
    pl = fold.plan
    unseen = np.isin(ds.tx, np.concatenate([pl.claimed, pl.attackers]))
    cal = np.isin(ds.tx, fold.train_devs) & (ds.day == fold.days["enroll_day"]) & np.isin(ds.rx, fold.train_rx) & ~pl.reserved
    return np.unique(np.concatenate([np.flatnonzero(unseen | cal), fold.bank_idx]))


def get_views(ds, cfg, fold: Fold, encoders: dict, tag: str = "", log=print) -> dict:
    edir = out_dir(cfg) / "embeddings" / f"fold{fold.k}"
    edir.mkdir(parents=True, exist_ok=True)
    need = needed_packets(ds, fold)
    views = {}
    for kind, encs in encoders.items():
        views[kind] = []
        for i, enc in enumerate(encs):
            name = f"{kind}{tag}_s{i}"
            path = edir / f"{name}.npz"
            if path.exists():
                v = NetView.load(path, name, enc, ds)
                if np.array_equal(v.idx, need):
                    views[kind].append(v)
                    continue
                log(f"fold {fold.k}: {path.name} does not match this fold's packets, re-embedding")
            t0 = time.time()
            v = NetView(name, enc, ds, need, fold.plan.ref_by_rx)
            v.save(path)
            log(f"fold {fold.k}: embedded {len(need)} packets with {name} in {time.time() - t0:.0f} s")
            views[kind].append(v)
    return views


def make_systems(ds, cfg, fold: Fold, views: dict, agg: str = "emb", systems_cfg: dict | None = None) -> dict:
    plda = {}
    for kind, vs in views.items():
        for v in vs:
            plda[v.name] = fit_plda(v, ds, fold.bank_idx, cfg["backend"]["plda_dim"])
    out = {}
    for name, sc in (systems_cfg or cfg["systems"]).items():
        fams = []
        ok = True
        for kind, be in sc["families"]:
            if kind not in views or not views[kind]:
                ok = False
                break
            vs = views[kind]
            fams.append(Family(kind, vs, ["cos" if be == "cos" else plda[v.name] for v in vs], agg=agg))
        if ok:
            out[name] = System(name, fams)
    return out


def quality_masks(ds, cfg, fold: Fold, modes=("none", "global", "per_rx")) -> dict:
    need = needed_packets(ds, fold)
    out = {}
    for mode in modes:
        qc = QualityCheck(mode, cfg["quality"]["rate"]).fit(ds, fold.plan.ref_by_rx, fold.train_idx)
        out[mode] = (qc, None if mode == "none" else qc.mask(ds, need))
    return out


def gate_report(ds, fold: Fold, masks: dict) -> dict:
    """Share of packets that pass each check, per receiver, for the unseen devices (fairness of the check)."""
    pl = fold.plan
    rep = {}
    for mode, (_, ok) in masks.items():
        if ok is None:
            continue
        rows = {}
        for r in range(len(ds.rx_names)):
            ii = np.flatnonzero(np.isin(ds.tx, np.concatenate([pl.claimed, pl.attackers])) & (ds.rx == r) & ~pl.reserved)
            if len(ii):
                rows[ds.rx_names[r]] = float(ok[ii].mean())
        v = np.array(list(rows.values()))
        rep[mode] = {"by_rx": rows, "min": float(v.min()), "max": float(v.max()), "spread": float(v.max() - v.min()), "mean": float(v.mean())}
    return rep


def load_fold(ds, cfg, k: int, log=print) -> Fold:
    fold = build_fold(ds, cfg, k)
    save_json(fold_summary(ds, fold), out_dir(cfg) / "folds" / f"fold{k}.json")
    return fold
