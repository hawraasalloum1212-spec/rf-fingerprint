"""Step 2: cross-validation on ManyTx (development evidence; the locked test comes later).

Per fold: train (or load) 2 CRNN + 2 spectrum CNN + 1 ORACLE-style CNN, embed, then score on identical trials
  * the six candidate systems (configs/default.yaml: systems) with the final design (matched two-session templates,
    per-receiver quality check, 1 and 4 packets)
  * one-at-a-time ablations of the scoring design (template variant, quality check, score vs embedding averaging)
  * the comparators: non-ML (CFO + spectrum template), hand-crafted LDA, ORACLE-style CNN
Writes <out_dir>/results/cv/fold<k>.json and per-trial scores <out_dir>/results/cv/scores_fold<k>.npz.
"""
from __future__ import annotations

import time

import numpy as np

from _common import dataset, folds_of, setup
from rffa.backend import Family, System
from rffa.baselines import NonMLFamily, lda_family, lda_view, tuning_trials
from rffa.config import config_hash
from rffa.evaluate import QueryCache, evaluate, per_group
from rffa.io import save_json, save_npz
from rffa.pipeline import (gate_report, get_encoders, get_views, load_fold, make_systems, needed_packets, out_dir,
                           quality_masks, ref_all)
from rffa.train import fit_hw_normalizer


def strip(r):
    return {k: v for k, v in r.items() if k != "raw"}


def run_fold(ds, cfg, k, log):
    t0 = time.time()
    fold = load_fold(ds, cfg, k, log)
    pl = fold.plan
    log(f"fold {k}: {len(fold.train_devs)} training devices, {len(pl.claimed)} claimed, {len(pl.attackers)} attackers | "
        + ", ".join(f"{p}: {int(s.label.sum())}+{int((s.label == 0).sum())} trials" for p, s in pl.slots.items()))
    enc = get_encoders(ds, cfg, fold, ("crnn", "spec", "oracle"), log=log)
    views = get_views(ds, cfg, fold, enc, log=log)
    nets = {k_: v for k_, v in views.items() if k_ in ("crnn", "spec")}
    systems = make_systems(ds, cfg, fold, nets)
    masks = quality_masks(ds, cfg, fold)
    qc = QueryCache(ds, pl)
    gate = cfg["quality"]["mode"]
    ok = masks[gate][1]
    E = cfg["eval"]
    far = E["far_targets"]
    res = {"fold": k, "config_hash": config_hash(cfg), "gate": gate,
           "networks": {kind: [{kk: vv for kk, vv in e.meta.items() if kk != "history"} for e in es] for kind, es in enc.items()},
           "training_curves": {kind: [e.meta.get("stage1", {}).get("history", e.meta.get("history")) for e in es] for kind, es in enc.items()},
           "quality_pass_rates": gate_report(ds, fold, masks), "candidates": {}, "ablations": {}, "baselines": {}, "fairness": {}}
    scores = {}

    # ---- candidates, final design
    for name, s in systems.items():
        for m in cfg["protocol"]["m_list"]:
            r, raw = evaluate(s, ds, pl, qc, "two", m, gate, ok, far, E["n_boot"], E["boot_seed"])
            res["candidates"][f"{name}|m{m}"] = r
            if m == 1:
                for p, v in raw.items():
                    for kk in ("score", "label", "claim", "rx"):
                        scores[f"{name}|{p}|{kk}"] = v[kk]
                thr = r["thresholds"]["0.01"]
                main_raw = {p: raw[p] for p in r["main_protocols"]}
                res["fairness"][name] = {"by_receiver": {ds.rx_names[g]: v for g, v in per_group(main_raw, "rx", thr).items()},
                                         "by_claimed_device": {ds.tx_names[g]: v for g, v in per_group(main_raw, "claim", thr).items()}}
        log(f"fold {k}: {name:12s} main EER m=1 {res['candidates'][name + '|m1']['main_EER']:.4f} | m=4 "
            f"{res['candidates'][name + '|m4']['main_EER']:.4f} | TAR@1%FAR m=1 {res['candidates'][name + '|m1']['main_TAR@1%FAR']:.3f}")

    # ---- one-at-a-time ablations of the scoring design (same networks, same trials)
    abl = {}
    for name, s in systems.items():
        for m in cfg["protocol"]["m_list"]:
            for variant in [v for v in pl.variants if v != "two"]:
                abl[f"{name}|m{m}|template={variant}"] = evaluate(s, ds, pl, qc, variant, m, gate, ok, far)[0]
            for g in ("none", "global", "per_rx"):
                if g != gate:
                    abl[f"{name}|m{m}|check={g}"] = evaluate(s, ds, pl, qc, "two", m, g, masks[g][1], far)[0]
    for name, s in make_systems(ds, cfg, fold, nets, agg="score").items():
        m = max(cfg["protocol"]["m_list"])
        abl[f"{name}|m{m}|average=scores"] = evaluate(s, ds, pl, qc, "two", m, gate, ok, far)[0]
    res["ablations"] = {kk: {x: v[x] for x in ("main_EER", "main_TAR@1%FAR", "main_FAR@thr1%", "protocols")} for kk, v in abl.items()}

    # ---- comparators
    need = needed_packets(ds, fold)
    T_t, Q_t, lab_t, need_t = tuning_trials(ds, fold.train_devs, fold.train_rx,
                                            (fold.days["train_days"][0], fold.days["train_days"][-1], fold.days["enroll_day"]))
    nm = NonMLFamily(ds, np.union1d(need, need_t), band_mhz=cfg["attack"]["band_mhz"])
    res["baselines"]["nonml_tuning"] = nm.tune(T_t, Q_t, lab_t)
    hwn = fit_hw_normalizer(ds, ref_all(fold))
    comp = {"nonml": System("nonml", [nm]), "lda_cos": System("lda_cos", [lda_family(lda_view(ds, hwn, fold.bank_idx, need))]),
            "oracle_cos": System("oracle_cos", [Family("oracle", views["oracle"], ["cos"])])}
    w = nm.w
    nm.w = 1e3
    for m in cfg["protocol"]["m_list"]:
        res["baselines"][f"nonml_cfo_only|m{m}"] = evaluate(comp["nonml"], ds, pl, qc, "two", m, gate, ok, far)[0]
    nm.w = w
    for name, s in comp.items():
        for m in cfg["protocol"]["m_list"]:
            r, raw = evaluate(s, ds, pl, qc, "two", m, gate, ok, far, E["n_boot"], E["boot_seed"])
            res["baselines"][f"{name}|m{m}"] = r
            if m == 1:
                for p, v in raw.items():
                    scores[f"{name}|{p}|score"] = v["score"]
        log(f"fold {k}: {name:12s} main EER m=1 {res['baselines'][name + '|m1']['main_EER']:.4f}")
    res["seconds"] = time.time() - t0
    d = out_dir(cfg) / "results" / "cv"
    save_json(res, d / f"fold{k}.json")
    save_npz(d / f"scores_fold{k}.npz", **{kk.replace("/", "_"): v for kk, v in scores.items()})
    log(f"fold {k} done in {res['seconds'] / 60:.1f} min")


def main():
    args, cfg, log = setup(__doc__, lambda ap: ap.add_argument("--force", action="store_true", help="rerun finished folds"))
    ds = dataset(cfg)
    log(ds.summary())
    for k in folds_of(args, cfg):
        if (out_dir(cfg) / "results" / "cv" / f"fold{k}.json").exists() and not args.force:
            log(f"fold {k}: results exist, skipped (use --force to rerun)")
            continue
        run_fold(ds, cfg, k, log)


if __name__ == "__main__":
    main()
