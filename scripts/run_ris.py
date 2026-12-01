"""Step 4: the approved constraint, an RIS in the room (BRISC responses), on the candidate systems.

Conditions: no RIS / RIS shape only / random configuration / adaptive (strongest) configuration, at 20, 10 and 0 dB SNR
and without added noise. Only the tested packets pass through the RIS; templates and thresholds are those of the
system without RIS (they were set before the RIS was there). Writes <out_dir>/results/ris/fold<k>.json.
"""
from __future__ import annotations

import numpy as np

from _common import dataset, folds_of, setup
from rffa.backend import NetView
from rffa.evaluate import QueryCache, evaluate
from rffa.features import hw_raw
from rffa.io import save_json
from rffa.metrics import summary
from rffa.pipeline import get_encoders, get_views, load_fold, make_systems, out_dir, quality_masks
from rffa.protocol import MAIN
from rffa.ris import RISBank


def main():
    args, cfg, log = setup(__doc__)
    ds = dataset(cfg)
    bank = RISBank(cfg["paths"]["brisc_means"], cfg, L=ds.X.shape[1])
    log(f"RIS bank: {bank.describe()}")
    conds = [("none", None), ("shape", None)] + [(c, s) for s in cfg["ris"]["snr_db"] for c in ("none", "shape", "random", "strongest")]
    for k in folds_of(args, cfg):
        path = out_dir(cfg) / "results" / "ris" / f"fold{k}.json"
        if path.exists():
            continue
        fold = load_fold(ds, cfg, k, log)
        enc = get_encoders(ds, cfg, fold, ("crnn", "spec"), log=log)
        views = get_views(ds, cfg, fold, enc, log=log)
        systems = make_systems(ds, cfg, fold, views)
        qcheck, _ = quality_masks(ds, cfg, fold, modes=("per_rx",))["per_rx"]
        qc = QueryCache(ds, fold.plan)
        Qs = {p: qc.get(p, fold.plan.slots[p], 1, "none", None) for p in MAIN}
        qidx = np.unique(np.concatenate([Q[Q >= 0] for Q in Qs.values()]))
        x = np.asarray(ds.X[qidx], np.float64)
        pw = (np.abs(x[..., 0] + 1j * x[..., 1]) ** 2).mean(1)
        res = {"fold": k, "bank": bank.describe(), "conditions": {}}
        allv = {v.name: v for vs in views.values() for v in vs}
        for ci, (cond, snr) in enumerate(conds):
            c = bank.apply(ds.iq(qidx), cond, snr, seed=1000 * k + ci)
            cn = c / np.sqrt((np.abs(c) ** 2).mean(1, keepdims=True) + 1e-20)
            hw = hw_raw(cn, raw_power=pw)
            passes = np.zeros(ds.N, bool)
            passes[qidx] = qcheck.passes_complex(cn, ds.rx[qidx])
            newv = {}
            for name, v in allv.items():
                keep = np.setdiff1d(v.idx, qidx)
                emb = np.concatenate([v.embed_new(cn, ds.rx[qidx], hw if v.encoder.kind == "crnn" else None), v.get(keep)])
                idx = np.r_[qidx, keep]
                o = np.argsort(idx)
                newv[name] = NetView(name, v.encoder, ds, idx[o], {}, emb=emb[o], rxm=v.rxm)
            key = f"{cond}|{'clean' if snr is None else str(snr) + 'dB'}"
            res["conditions"][key] = {"pass_rate": float(passes[qidx].mean())}
            for sname, s in systems.items():
                s2 = s.rebind(newv)
                r, raw = evaluate(s2, ds, fold.plan, qc, "two", 1, "none", None, cfg["eval"]["far_targets"], protocols=MAIN)
                lab = np.concatenate([raw[p]["label"] for p in MAIN])
                sc = np.concatenate([raw[p]["score"] for p in MAIN])
                Qa = np.concatenate([Qs[p][:, 0] for p in MAIN])
                judged = (Qa >= 0) & passes[np.maximum(Qa, 0)]
                res["conditions"][key][sname] = {"main_EER": r["main_EER"], "main_TAR@1%FAR": r["main_TAR@1%FAR"],
                                                 "FAR_at_thr1%": r["main_FAR@thr1%"],
                                                 "TAR_at_thr1%": float(np.mean([r["protocols"][p]["at_threshold"]["0.01"]["TAR"] for p in MAIN])),
                                                 "with_check": summary(lab[judged], sc[judged])}
            log(f"fold {k}: RIS {key}: " + ", ".join(f"{n} {res['conditions'][key][n]['main_EER']:.3f}" for n in systems))
        save_json(res, path)


if __name__ == "__main__":
    main()
