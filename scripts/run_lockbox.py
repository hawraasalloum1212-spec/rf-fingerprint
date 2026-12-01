"""Lockbox step 4: score the frozen systems ONCE on the locked test. Nothing is trained, tuned or selected here.

Per fold: that fold's networks, PLDA back-ends (fitted on ManyTx training devices), non-ML weight and LDA are reused as
they are. At the new receivers only label-free statistics are re-estimated from known devices' traffic (receiver means,
quality-check reference) and thresholds from known-device calibration impostors, as an operator would do when a new access
point is installed. The primary result is the selected system (results/selection.json); every other system is secondary.
A second run is refused unless --rerun-reason is given, and every run is appended to lockbox/ACCESS_LOG.md.
"""
from __future__ import annotations

import copy
import json

import numpy as np

from _common import ROOT, dataset, setup
from rffa.attacks import run_attack
from rffa.backend import Family, NetView, System
from rffa.baselines import NonMLFamily, lda_family
from rffa.data import load_dataset
from rffa.evaluate import QueryCache, evaluate
from rffa.io import save_json
from rffa.lockbox import MANIFEST, log_access, verify_freeze
from rffa.pipeline import get_views, load_fold, make_systems, out_dir
from rffa.protocol import build_lockbox_plan
from rffa.quality import QualityCheck
from rffa.train import Encoder, fit_hw_normalizer, get_device, l2n


def main():
    args, cfg, log = setup(__doc__, lambda ap: ap.add_argument("--rerun-reason", default=None))
    rec = verify_freeze()
    dest = ROOT / "results" / "lockbox"
    if dest.exists() and any(dest.glob("fold*.json")) and not args.rerun_reason:
        raise SystemExit("The locked test was already scored. A rerun needs --rerun-reason, which is logged and must be reported.")
    log_access("EVALUATE", f"frozen {rec['frozen_at']} git {rec.get('git_commit')}" + (f" | RERUN: {args.rerun_reason}" if args.rerun_reason else ""))
    sel = json.load(open(ROOT / "results" / "selection.json"))
    primary = sel.get("selected") or sel.get("fallback")
    man = json.load(open(MANIFEST))
    ds = dataset(cfg)
    dsL = load_dataset(cfg["paths"]["lockbox_dir"] + "/cache")
    log(dsL.summary())
    new_cl = np.array([dsL.tx_names.index(t) for t in man["new_claimed"]], np.int64)
    new_at = np.array([dsL.tx_names.index(t) for t in man["new_attackers"]], np.int64)
    dev = get_device(cfg)
    for k in (args.folds if args.folds is not None else range(cfg["protocol"]["n_folds"])):
        fold = load_fold(ds, cfg, k, log)
        mdir = out_dir(cfg) / "models" / f"fold{k}"
        enc = {kind: [Encoder.load(mdir / f"{kind}_s{s}.pt", dev) for s in (cfg["training"]["seeds"] if kind != "oracle" else [0])]
               for kind in ("crnn", "spec", "oracle")}
        views = get_views(ds, cfg, fold, enc, log=log)                      # ManyTx embeddings (cached), for the PLDA back-ends
        systems = make_systems(ds, cfg, fold, {kk: v for kk, v in views.items() if kk != "oracle"})
        claimed = np.union1d(fold.plan.claimed, new_cl)
        attackers = np.union1d(fold.plan.attackers, new_at)
        plan = build_lockbox_plan(dsL, cfg, claimed, attackers, fold.train_devs, seed=cfg["protocol"]["fold_seed"] + 77 * (k + 1))
        ref = np.sort(np.concatenate([v for v in plan.ref_by_rx.values() if len(v)]))
        need = np.unique(np.concatenate([np.flatnonzero(np.isin(dsL.tx, np.concatenate([claimed, attackers]))),
                                         np.flatnonzero(np.isin(dsL.tx, fold.train_devs) & (dsL.day == plan.days["enroll_day"]) & ~plan.reserved)]))
        hwL = fit_hw_normalizer(dsL, ref)
        vL = {}
        for kind, es in enc.items():
            for i, e in enumerate(es):
                e2 = copy.copy(e)
                if e.hw_norm is not None:
                    e2.hw_norm = e.hw_norm.refit_means(np.asarray(dsL.hw[ref]), dsL.rx[ref], len(dsL.rx_names))
                vL[f"{kind}_s{i}"] = NetView(f"{kind}_s{i}", e2, dsL, need, plan.ref_by_rx)
        sysL = {n: s.rebind(vL) for n, s in systems.items()}
        # comparators, frozen from the development fold
        cvres = json.load(open(out_dir(cfg) / "results" / "cv" / f"fold{k}.json"))
        nm = NonMLFamily(dsL, need, cfg["attack"]["band_mhz"])
        from rffa.baselines import tuning_trials    # the same tuning as run_cv.py, on training devices only
        T_t, Q_t, lab_t, _ = tuning_trials(ds, fold.train_devs, fold.train_rx, (fold.days["train_days"][0], fold.days["train_days"][-1], fold.days["enroll_day"]))
        nm_dev = NonMLFamily(ds, np.unique(np.concatenate([Q_t.ravel()] + list(T_t))), cfg["attack"]["band_mhz"])
        nm_dev.tune(T_t, Q_t, lab_t)
        nm.s1, nm.s2, nm.w = nm_dev.s1, nm_dev.s2, nm_dev.w
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        hwM = fit_hw_normalizer(ds, np.sort(np.concatenate([v for v in fold.plan.ref_by_rx.values() if len(v)])))
        Fb = hwM.transform(np.asarray(ds.hw[fold.bank_idx]), ds.rx[fold.bank_idx])
        lda = LinearDiscriminantAnalysis(n_components=min(len(fold.train_devs) - 1, 64)).fit(Fb, ds.tx[fold.bank_idx])
        hwM_L = hwM.refit_means(np.asarray(dsL.hw[ref]), dsL.rx[ref], len(dsL.rx_names))
        embL = l2n(lda.transform(hwM_L.transform(np.asarray(dsL.hw[need]), dsL.rx[need]))).astype(np.float32)
        lda_v = NetView("lda", None, dsL, need, {}, emb=embL, rxm=np.zeros((len(dsL.rx_names), embL.shape[1]), np.float32))
        comps = {"nonml": System("nonml", [nm]), "lda_cos": System("lda_cos", [lda_family(lda_v)]),
                 "oracle_cos": System("oracle_cos", [Family("oracle", [vL["oracle_s0"]], ["cos"])])}
        gate = cfg["quality"]["mode"]
        qcheck = QualityCheck(gate, cfg["quality"]["rate"]).fit(dsL, plan.ref_by_rx, None)
        ok = None if gate == "none" else qcheck.mask(dsL, need)
        qc = QueryCache(dsL, plan)
        res = {"fold": k, "primary": primary, "frozen": rec["frozen_at"], "claimed_manytx": int(len(fold.plan.claimed)),
               "claimed_new": int(len(new_cl)), "attackers": int(len(attackers)), "systems": {}}
        thr, gen = {}, {}
        for n, s in {**sysL, **comps}.items():
            for m in cfg["protocol"]["m_list"]:
                r, raw = evaluate(s, dsL, plan, qc, "two", m, gate, ok, cfg["eval"]["far_targets"], cfg["eval"]["n_boot"], cfg["eval"]["boot_seed"])
                cv_thr = cvres["candidates" if n in sysL else "baselines"].get(f"{n}|m{m}", {}).get("thresholds", {}).get("0.01")
                v = raw["lockbox/week"]
                fin = np.isfinite(v["score"])
                if cv_thr is not None and n in sysL:
                    r["FAR_at_development_threshold"] = float((v["score"][fin & (v["label"] == 0)] >= cv_thr).mean())
                    r["TAR_at_development_threshold"] = float((v["score"][fin & (v["label"] == 1)] >= cv_thr).mean())
                newc = np.isin(v["claim"], new_cl)
                from rffa.metrics import summary
                r["subsets"] = {"claimed_new_transmitters": summary(v["label"][fin & newc], v["score"][fin & newc]),
                                "claimed_manytx_unseen": summary(v["label"][fin & ~newc], v["score"][fin & ~newc])}
                res["systems"][f"{n}|m{m}"] = r
                if m == 1 and n in sysL:
                    thr[n] = r["thresholds"]
                    gen[n] = {"lockbox/week": v["score"][fin & (v["label"] == 1)]}
            log(f"lockbox fold {k}: {n:12s} EER m=1 {res['systems'][n + '|m1']['main_EER']:.4f}")
        res["attack"] = run_attack(dsL, plan, cfg, {primary: sysL[primary]}, {primary: thr[primary]}, qcheck, {primary: gen[primary]},
                                   seed=k, log=log, prx={"lockbox/week": np.arange(len(dsL.rx_names))})
        save_json(res, out_dir(cfg) / "results" / "lockbox" / f"fold{k}.json")
        save_json(res, dest / f"fold{k}.json")
        log_access("RESULT", f"fold {k}: {primary} EER m=1 {res['systems'][primary + '|m1']['main_EER']:.4f}")


if __name__ == "__main__":
    main()
