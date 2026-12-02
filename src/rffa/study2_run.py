"""Second study (PREREGISTRATION_v2.md): one fold of the development or the test phase.

prepare_fold()  loads the fold's trained networks and embeds the lockbox cache (torch, GPU). Nothing is trained.
score_fold()    builds the four candidate back-ends, scores the trials, the groups and the copy attack (numpy; the
                attack alone needs torch). Kept apart so the scoring path can be tested without a GPU.

As in the first locked test, only label-free statistics are re-estimated at the new receivers (receiver means,
quality-check reference, thresholds from known-device impostors). New here: crnn_plda_adapt, whose PLDA statistics are
moved towards the enrollment packets of the enrolled devices (backend.PLDA.fit_adapted). Enrollment packets are what an
operator holds after enrolling devices; no test-day packet is used for any statistic.
"""
from __future__ import annotations

import numpy as np

from . import study2 as S2
from .backend import PLDA, Family, NetView, System
from .evaluate import QueryCache, evaluate
from .protocol import build_lockbox_plan
from .quality import QualityCheck


def make_plan(dsL, cfg, train_devs, R: dict, k: int, phase: str):
    seed = cfg["protocol"]["fold_seed"] + 77 * (k + 1) + S2.SEED_OFFSET[phase]
    plan = build_lockbox_plan(dsL, cfg, R["claimed"], R["attackers"], train_devs, seed=seed)
    D = plan.days
    need = np.unique(np.concatenate([
        np.flatnonzero(np.isin(dsL.tx, np.union1d(R["claimed"], R["attackers"]))),
        np.flatnonzero(np.isin(dsL.tx, train_devs) & (dsL.day == D["enroll_day"]) & ~plan.reserved)]))
    ref = np.sort(np.concatenate([v for v in plan.ref_by_rx.values() if len(v)]))
    touched = np.union1d(need, ref)
    assert not np.isin(dsL.tx[touched], R["excluded"]).any(), "a packet of an excluded (test) transmitter would be read"
    return plan, need, ref


def enrollment_packets(dsL, plan) -> np.ndarray:
    enr = np.unique(np.concatenate([np.asarray(v, np.int64) for v in plan.templates["two"].values()]))
    assert not (dsL.day[enr] == plan.days["test_day"]).any(), "an enrollment packet is from the test day"
    return enr


def build_systems(ds, dsL, cfg, bank_idx, train_views: dict, lock_views: dict, plan, alphas: dict) -> dict:
    """train_views: ManyTx views (the PLDA's training devices); lock_views: the same networks on the lockbox cache.
    alphas: system name -> adaptation weight of the adapted candidates."""
    dim = cfg["backend"]["plda_dim"]
    crnn = sorted(n for n in lock_views if n.startswith("crnn_"))
    spec = sorted(n for n in lock_views if n.startswith("spec_"))
    cv, sv = [lock_views[n] for n in crnn], [lock_views[n] for n in spec]
    yb = ds.tx[bank_idx]
    base = {n: PLDA().fit(train_views[n].get(bank_idx), yb, dim) for n in crnn}
    out = {"crnn_cos": System("crnn_cos", [Family("crnn", cv, ["cos"] * len(cv))]),
           "crnn_plda": System("crnn_plda", [Family("crnn", cv, [base[n] for n in crnn])])}
    if sv:
        out["fusion_cos"] = System("fusion_cos", [Family("crnn", cv, ["cos"] * len(cv)), Family("spec", sv, ["cos"] * len(sv))])
    if alphas:
        enr = enrollment_packets(dsL, plan)
        ye = dsL.tx[enr]
        for name, a in alphas.items():
            pl = [PLDA().fit_adapted(train_views[n].get(bank_idx), yb, lock_views[n].get(enr), ye, dim, float(a)) for n in crnn]
            out[name] = System(name, [Family("crnn", cv, pl)])
    return out


def score_fold(ds, dsL, cfg, k: int, phase: str, R: dict, plan, need, train_views: dict, lock_views: dict, bank_idx,
               alphas: dict, attack: bool = True, log=print):
    """Returns (results dict, trial definition, {system: per-trial scores})."""
    systems = build_systems(ds, dsL, cfg, bank_idx, train_views, lock_views, plan, alphas)
    gate = cfg["quality"]["mode"]
    qcheck = QualityCheck(gate, cfg["quality"]["rate"]).fit(dsL, plan.ref_by_rx, None)
    ok = None if gate == "none" else qcheck.mask(dsL, need)
    qc = QueryCache(dsL, plan)
    names = lambda ids: [dsL.tx_names[i] for i in ids]  # noqa: E731
    res = {"study": S2.STUDY, "phase": phase, "fold": k, "alphas": {n: float(a) for n, a in alphas.items()},
           "roles": {"new_hardware": names(R["new"]), "new_hardware_ids": [int(i) for i in R["new"]], "claimed": names(R["claimed"]), "attackers": names(R["attackers"]),
                     "excluded": names(R["excluded"])}, "systems": {}}
    thr, gen, scores, trial = {}, {}, {}, None
    for n, s in systems.items():
        r, raw = evaluate(s, dsL, plan, qc, "two", 1, gate, ok, cfg["eval"]["far_targets"], 0, 0)
        v = raw[S2.PROTOCOL]
        if trial is None:
            trial = v
        else:
            assert np.array_equal(trial["claim"], v["claim"]) and np.array_equal(trial["label"], v["label"]), "trials differ"
        p = r["protocols"][S2.PROTOCOL]
        res["systems"][n] = {
            "main_EER": r["main_EER"], "main_TAR@1%FAR": r["main_TAR@1%FAR"], "thresholds": r["thresholds"],
            "calibration": r["calibration"], "at_threshold": p["at_threshold"], "coverage_genuine": p["coverage_genuine"],
            "look_alike_FAR": p.get("look_alike_FAR"),
            "groups": S2.group_metrics(v["label"], v["score"], v["claim"], R["new"], r["thresholds"]["0.01"])}
        thr[n] = r["thresholds"]
        fin = np.isfinite(v["score"])
        gen[n] = {S2.PROTOCOL: v["score"][fin & (v["label"] == 1)]}
        scores[n] = v["score"]
        g = res["systems"][n]["groups"]
        log(f"{S2.STUDY} {phase} fold {k}: {n:22s} EER {r['main_EER']:.4f} | TAR@1%FAR new hardware "
            f"{g['new_hardware']['TAR@1%FAR']:.3f}, ManyTx {g['manytx']['TAR@1%FAR']:.3f}")
    if attack:
        from .attacks import run_attack      # torch
        res["attack"] = run_attack(dsL, plan, cfg, systems, thr, qcheck, gen, seed=k, log=log,
                                   prx={S2.PROTOCOL: np.arange(len(dsL.rx_names))},
                                   groups={"new_hardware": R["new"], "manytx": R["manytx"]})
    return res, trial, scores


def prepare_fold(ds, dsL, cfg, k: int, phase: str, manifest: dict, log=print):
    """The fold's frozen networks (trained by run_cv.py), their ManyTx views and their views of the lockbox cache."""
    import copy

    from .pipeline import get_views, load_fold, out_dir
    from .train import Encoder, get_device

    assert dsL.tx_names[: len(ds.tx_names)] == ds.tx_names, "the lockbox cache must list the ManyTx transmitters first"
    fold = load_fold(ds, cfg, k, log)
    R = S2.roles(manifest, phase, fold.plan.claimed, fold.plan.attackers, dsL.tx_names)
    plan, need, ref = make_plan(dsL, cfg, fold.train_devs, R, k, phase)
    dev = get_device(cfg)
    mdir = out_dir(cfg) / "models" / f"fold{k}"
    enc = {kind: [Encoder.load(mdir / f"{kind}_s{s}.pt", dev) for s in cfg["training"]["seeds"]] for kind in ("crnn", "spec")}
    views = get_views(ds, cfg, fold, enc, log=log)
    train_views = {v.name: v for vs in views.values() for v in vs}
    lock_views = {}
    for kind, es in enc.items():
        for i, e in enumerate(es):
            e2 = copy.copy(e)
            if e.hw_norm is not None:
                e2.hw_norm = e.hw_norm.refit_means(np.asarray(dsL.hw[ref]), dsL.rx[ref], len(dsL.rx_names))
            lock_views[f"{kind}_s{i}"] = NetView(f"{kind}_s{i}", e2, dsL, need, plan.ref_by_rx)
    return fold, R, plan, need, train_views, lock_views
