"""Score a system on a plan: thresholds from calibration impostors, every protocol, look-alikes, coverage."""
from __future__ import annotations

import numpy as np

from . import metrics as M
from .protocol import MAIN, draw_queries


class QueryCache:
    """Query packets of every trial for a given (trial set, m, quality mask): identical for every system."""

    def __init__(self, ds, plan):
        self.ds, self.plan, self.c = ds, plan, {}

    def get(self, key: str, slots, m: int, gate_name: str, ok):
        k = (key, m, gate_name)
        if k not in self.c:
            self.c[k] = draw_queries(self.ds, self.plan, slots, m, ok)
        return self.c[k]


def _templates(plan, variant, slots):
    return [plan.template_idx(variant, c, r) for c, r in zip(slots.claim, slots.rx)]


def score_slots(system, plan, variant, slots, Q):
    """System scores of the trials whose queries exist; NaN elsewhere."""
    T = _templates(plan, variant, slots)
    valid = (Q[:, 0] >= 0) & np.array([t is not None for t in T])
    s = np.full(len(slots), np.nan)
    if valid.any():
        Tv = [t for t, v in zip(T, valid) if v]
        fam = [f.scores(Tv, Q[valid]) for f in system.families]
        s[valid] = system.combine(fam)
    return s


def evaluate(system, ds, plan, qc: QueryCache, variant: str, m: int, gate_name: str, ok, far_targets=(0.01, 0.001),
             n_boot: int = 0, boot_seed: int = 0, protocols=None) -> tuple[dict, dict]:
    """Returns (results, per-trial scores). Thresholds are fixed on calibration impostors before any test trial is scored."""
    # calibration: family scores first (they standardise the fusion), then the system score and the thresholds
    Qc = qc.get("cal", plan.cal, m, gate_name, ok)
    Tc = _templates(plan, variant, plan.cal)
    vc = (Qc[:, 0] >= 0) & np.array([t is not None for t in Tc])
    Tcv = [t for t, v in zip(Tc, vc) if v]
    fam_cal = [f.scores(Tcv, Qc[vc]) for f in system.families]
    if len(system.families) > 1:
        system.set_stats(fam_cal)
    cal = system.combine(fam_cal)
    thr = {f"{far:g}": M.threshold_at_far(cal, far) for far in far_targets}
    res = {"system": system.name, "variant": variant, "m": m, "gate": gate_name, "thresholds": thr,
           "calibration": {"n": int(vc.sum()), "coverage": float(vc.mean())}, "protocols": {}}
    raw = {}
    for name in (protocols or plan.slots.keys()):
        sl = plan.slots[name]
        Q = qc.get(name, sl, m, gate_name, ok)
        s = score_slots(system, plan, variant, sl, Q)
        fin = np.isfinite(s)
        r = M.summary(sl.label[fin], s[fin])
        r["coverage_genuine"] = float(fin[sl.label == 1].mean()) if (sl.label == 1).any() else float("nan")
        r["coverage_impostor"] = float(fin[sl.label == 0].mean()) if (sl.label == 0).any() else float("nan")
        r["at_threshold"] = {k: M.op_point(sl.label[fin], s[fin], t) for k, t in thr.items()}
        if n_boot:
            r["EER_boot90"] = M.device_bootstrap(sl.label, s, sl.claim, n_boot, boot_seed)
        if name in plan.look and len(plan.look[name]):
            lk = plan.look[name]
            Ql = qc.get("look:" + name, lk, m, gate_name, ok)
            sl_ = score_slots(system, plan, variant, lk, Ql)
            f2 = np.isfinite(sl_)
            r["look_alike_FAR"] = {k: float((sl_[f2] >= t).mean()) if f2.any() else float("nan") for k, t in thr.items()}
        res["protocols"][name] = r
        raw[name] = {"score": s.astype(np.float32), "label": sl.label, "claim": sl.claim, "rx": sl.rx, "actual": sl.actual}
    mains = [p for p in MAIN if p in res["protocols"]] or list(res["protocols"])
    res["main_protocols"] = mains
    res["main_EER"] = float(np.mean([res["protocols"][p]["EER"] for p in mains]))
    res["main_TAR@1%FAR"] = float(np.mean([res["protocols"][p]["TAR@1%FAR"] for p in mains]))
    res["main_FAR@thr1%"] = float(np.mean([res["protocols"][p]["at_threshold"]["0.01"]["FAR"] for p in mains]))
    if n_boot:
        lab = np.concatenate([raw[p]["label"] for p in mains])
        sc = np.concatenate([raw[p]["score"] for p in mains])
        cl = np.concatenate([raw[p]["claim"] for p in mains])
        res["main_EER_boot90"] = M.device_bootstrap(lab, sc, cl, n_boot, boot_seed)
    return res, raw


def per_group(raw: dict, key: str, thr: float) -> dict:
    """EER and FRR at a threshold for every value of key (rx or claim): who pays for the average."""
    out = {}
    lab = np.concatenate([v["label"] for v in raw.values()])
    sc = np.concatenate([v["score"] for v in raw.values()])
    grp = np.concatenate([v[key] for v in raw.values()])
    for g in np.unique(grp):
        m = (grp == g) & np.isfinite(sc)
        gen = m & (lab == 1)
        out[int(g)] = {"FRR": float((sc[gen] < thr).mean()) if gen.any() else float("nan"),
                       "FAR": float((sc[m & (lab == 0)] >= thr).mean()) if (m & (lab == 0)).any() else float("nan"),
                       "EER": M.eer(lab[m], sc[m]) if len(np.unique(lab[m])) == 2 else float("nan"), "n": int(m.sum())}
    return out
