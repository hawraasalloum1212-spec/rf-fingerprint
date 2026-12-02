"""Second study (PREREGISTRATION_v2.md): which scoring back-end serves never-seen hardware. NumPy only, no torch.

The first locked test showed that the selected system (crnn_plda) accepted 13 % of genuine packets of transmitters
outside ManyTx at 1 % FAR, against 81 % for ManyTx devices, and that plain cosine scoring did better there. This study
tests, on transmitters whose genuine trials were never scored, whether that holds and whether a PLDA moved towards the
enrolled devices does better still.

Roles of the 23 usable transmitters outside ManyTx (lockbox/manifest.json; 20-10 is not usable and stays unused):
  development  the 11 claimed in the first locked test ("new_claimed"). Their results are known, so they may be used to
               choose the adaptation weight. Their impostors are the fold's ManyTx attackers only.
  test         the 12 that were only attackers in the first locked test ("new_attackers"): never enrolled, no genuine
               trial of theirs was ever scored. Claimed in the test; the 11 development transmitters join the attackers.
The development phase never embeds or scores a packet of a test transmitter (asserted in study2_run.py).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import metrics as M

STUDY = "study2"
CANDIDATES = ("crnn_cos", "crnn_plda", "crnn_plda_adapt", "fusion_cos")
SIMPLICITY = {"crnn_cos": 1, "crnn_plda": 2, "crnn_plda_adapt": 3, "fusion_cos": 4}   # 1 = simplest
REFERENCE = "crnn_plda"                      # the first study's selection
SEED_OFFSET = {"dev": 5000, "test": 9000}    # trial seeds differ from the first locked test and between the phases
GROUPS = ("new_hardware", "manytx")
PROTOCOL = "lockbox/week"


def adapt_name(alpha: float) -> str:
    return f"crnn_plda_adapt@{alpha:g}"


# ---------------------------------------------------------------------- roles
def roles(manifest: dict, phase: str, fold_claimed, fold_attackers, tx_names: list) -> dict:
    """Claimed devices, attackers and the never-seen group of one fold and phase (indices into the lockbox cache)."""
    def ix(names):
        return np.array(sorted(tx_names.index(t) for t in names), np.int64)

    dev_tx, test_tx = ix(manifest["new_claimed"]), ix(manifest["new_attackers"])
    fc, fa = np.sort(np.asarray(fold_claimed, np.int64)), np.sort(np.asarray(fold_attackers, np.int64))
    if phase == "dev":
        new, attackers, excluded = dev_tx, fa, test_tx
    elif phase == "test":
        new, attackers, excluded = test_tx, np.union1d(fa, dev_tx), np.zeros(0, np.int64)
    else:
        raise ValueError(phase)
    claimed = np.union1d(fc, new)
    assert not np.intersect1d(dev_tx, test_tx).size, "a transmitter is both a development and a test device"
    assert not np.intersect1d(claimed, attackers).size, "a device is both claimed and an attacker"
    assert not np.intersect1d(np.union1d(claimed, attackers), excluded).size, "an excluded transmitter has a role"
    assert not np.intersect1d(fc, np.union1d(dev_tx, test_tx)).size, "a ManyTx device is listed as new hardware"
    return {"phase": phase, "claimed": claimed, "attackers": attackers, "new": new, "manytx": fc, "excluded": excluded}


# ---------------------------------------------------------------------- per-group metrics
def group_metrics(label, score, claim, new, thr: float) -> dict:
    """Metrics of the trials whose claimed device is never-seen hardware, a ManyTx device, or either.
    TAR@1%FAR is read from the group's own ROC (as in results/lockbox_analysis.md); TAR/FAR_at_threshold use the
    deployed threshold, calibrated on known-device impostors for all groups together."""
    label, score, claim = np.asarray(label), np.asarray(score, np.float64), np.asarray(claim)
    fin = np.isfinite(score)
    isnew = np.isin(claim, np.asarray(new))
    out = {}
    for g, m in (("all", fin), ("new_hardware", fin & isnew), ("manytx", fin & ~isnew)):
        r = M.summary(label[m], score[m])
        gen, imp = m & (label == 1), m & (label == 0)
        r["TAR_at_threshold"] = float((score[gen] >= thr).mean()) if gen.any() else float("nan")
        r["FAR_at_threshold"] = float((score[imp] >= thr).mean()) if imp.any() else float("nan")
        r["n_devices"] = int(len(np.unique(claim[gen])))
        out[g] = r
    return out


# ---------------------------------------------------------------------- per-trial score files
def save_trials(path: Path, v: dict, scores: dict) -> None:
    """One file per fold: the trial definition once, then one score row per system (float32)."""
    names = sorted(scores)
    np.savez_compressed(path, names=np.array(names), scores=np.stack([np.asarray(scores[n], np.float32) for n in names]),
                        label=np.asarray(v["label"], np.int8), claim=np.asarray(v["claim"], np.int32),
                        rx=np.asarray(v["rx"], np.int16), actual=np.asarray(v["actual"], np.int32))


def load_trials(path: Path) -> dict:
    z = np.load(path)
    names = [str(n) for n in z["names"]]
    return {"label": z["label"].astype(np.int64), "claim": z["claim"].astype(np.int64),
            "scores": {n: z["scores"][i].astype(np.float64) for i, n in enumerate(names)}}


# ---------------------------------------------------------------------- uncertainty: device bootstrap
def bootstrap_tar(trials: list, systems: list, devices, pairs=(), n_boot: int = 1000, seed: int = 0, far: float = 0.01) -> dict:
    """90 % interval of the fold-mean TAR at `far` (group ROC) when the given claimed devices are resampled with
    replacement; all trials claiming a device (genuine and impostor) move together, and the same resampled devices are
    used in every fold and for every system, so differences are paired. trials: one load_trials() dict per fold."""
    devices = np.asarray(sorted(set(np.asarray(devices).tolist())), np.int64)
    prep = []
    for t in trials:
        ok = np.all([np.isfinite(t["scores"][s]) for s in systems], 0)
        groups = {int(d): np.flatnonzero(ok & (t["claim"] == d)) for d in devices}
        prep.append((t, groups))

    def stat(pick):
        per_sys = {s: [] for s in systems}
        for t, groups in prep:
            idx = np.concatenate([groups[int(d)] for d in pick] + [np.zeros(0, np.int64)])
            lab = t["label"][idx]
            if len(np.unique(lab)) < 2:
                continue
            for s in systems:
                per_sys[s].append(M.tar_at_far(lab, t["scores"][s][idx], far))
        return {s: float(np.mean(v)) if v else float("nan") for s, v in per_sys.items()}

    point = stat(devices)
    rng = np.random.default_rng(seed)
    boots = [stat(rng.choice(devices, len(devices), replace=True)) for _ in range(n_boot)]
    out = {"n_devices": int(len(devices)), "n_boot": int(n_boot), "far": far, "systems": {}, "pairs": {}}
    for s in systems:
        v = np.array([b[s] for b in boots])
        v = v[np.isfinite(v)]
        out["systems"][s] = {"TAR": point[s], "p05": float(np.quantile(v, 0.05)), "p95": float(np.quantile(v, 0.95))}
    for a, b in pairs:
        d = np.array([bb[b] - bb[a] for bb in boots])
        d = d[np.isfinite(d)]
        out["pairs"][f"{b} - {a}"] = {"diff": point[b] - point[a], "p05": float(np.quantile(d, 0.05)),
                                      "p95": float(np.quantile(d, 0.95)), "share_positive": float((d > 0).mean())}
    return out


# ---------------------------------------------------------------------- aggregation over folds
def _mean_sd(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {"mean": float("nan"), "sd": float("nan"), "per_fold": []}
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "per_fold": v.round(5).tolist()}


def summarize(folds: list) -> dict:
    """Per system: per-group metrics and copy-attack acceptance, mean and sample sd over folds."""
    names = sorted(set.intersection(*[set(f["systems"]) for f in folds]))
    out = {}
    for n in names:
        row = {"main_EER": _mean_sd([f["systems"][n]["main_EER"] for f in folds]), "groups": {}}
        for g in ("all",) + GROUPS:
            row["groups"][g] = {k: _mean_sd([f["systems"][n]["groups"][g][k] for f in folds])
                                for k in ("EER", "TAR@1%FAR", "TAR_at_threshold", "FAR_at_threshold")}
        att = [f.get("attack", {}).get("systems", {}).get(n) for f in folds]
        if all(a is not None for a in att):
            row["attack_strongest"] = {"all": _mean_sd([a["strongest_accept"] for a in att])}
            for g in GROUPS:
                if all("by_group" in a and g in a["by_group"] for a in att):
                    row["attack_strongest"][g] = _mean_sd([a["by_group"][g]["strongest_accept"] for a in att])
        out[n] = row
    return out


def _att(row, g):
    return row.get("attack_strongest", {}).get(g, {}).get("mean", float("nan"))


def _tar(row, g):
    return row["groups"][g]["TAR@1%FAR"]["mean"]


# ---------------------------------------------------------------------- development: the adaptation weight
def choose_alpha(dev_folds: list, grid, guard_pts: float, bar: float) -> dict:
    """The weight with the highest never-seen-hardware TAR@1%FAR (mean over folds) among the weights that
    (a) keep the ManyTx-group TAR@1%FAR within guard_pts points of crnn_plda and (b) keep the strongest copy at or under
    the bar, overall and on never-seen hardware, when the attack was run. Ties go to the smaller weight. "none" when no
    weight qualifies (the adapted candidate is then dropped from the test)."""
    S = summarize(dev_folds)
    ref_m = _tar(S[REFERENCE], "manytx")
    rows = []
    for a in grid:
        n = adapt_name(a)
        if n not in S:
            continue
        r = S[n]
        tn, tm = _tar(r, "new_hardware"), _tar(r, "manytx")
        att_all, att_new = _att(r, "all"), _att(r, "new_hardware")
        guard = bool(tm >= ref_m - guard_pts / 100)
        attack = bool(all(not np.isfinite(x) or x <= bar for x in (att_all, att_new)))
        rows.append({"alpha": float(a), "TAR_new": tn, "TAR_manytx": tm, "copy_all": att_all, "copy_new": att_new,
                     "guard_ok": guard, "attack_ok": attack})
    ok = [r for r in rows if r["guard_ok"] and r["attack_ok"]]
    best = max(ok, key=lambda r: (round(r["TAR_new"], 6), -r["alpha"])) if ok else None
    ref = {n: {"TAR_new": _tar(S[n], "new_hardware"), "TAR_manytx": _tar(S[n], "manytx"), "copy_all": _att(S[n], "all"),
               "copy_new": _att(S[n], "new_hardware")} for n in ("crnn_plda", "crnn_cos", "fusion_cos") if n in S}
    return {"chosen_alpha": best["alpha"] if best else "none", "rows": rows, "references": ref, "n_folds": len(dev_folds),
            "rule": f"max TAR_new with TAR_manytx >= crnn_plda - {guard_pts:g} points and strongest copy <= {bar:.0%} "
                    "(overall and new hardware, when measured); ties to the smaller weight"}


# ---------------------------------------------------------------------- test: selection and hypotheses
def select(S: dict, bar: float, guard_pts: float, margin_pts: float) -> dict:
    """PREREGISTRATION_v2.md section 4. S: summarize() of the test folds, candidate names only."""
    ref_m = _tar(S[REFERENCE], "manytx")
    rows = {}
    for n, r in S.items():
        a_all, a_new = _att(r, "all"), _att(r, "new_hardware")
        rows[n] = {"TAR_new": _tar(r, "new_hardware"), "TAR_manytx": _tar(r, "manytx"), "copy_all": a_all, "copy_new": a_new,
                   "attack_ok": bool(np.isfinite(a_all) and np.isfinite(a_new) and a_all <= bar and a_new <= bar),
                   "guard_ok": bool(_tar(r, "manytx") >= ref_m - guard_pts / 100), "simplicity": SIMPLICITY.get(n, 9)}
        rows[n]["eligible"] = rows[n]["attack_ok"] and rows[n]["guard_ok"]
    elig = [n for n in rows if rows[n]["eligible"]]
    if not elig:
        fb = max(rows, key=lambda n: rows[n]["TAR_new"])
        return {"selected": None, "fallback": fb, "negative_security": True, "rows": rows}
    best = max(elig, key=lambda n: rows[n]["TAR_new"])
    near = [n for n in elig if rows[n]["TAR_new"] >= rows[best]["TAR_new"] - margin_pts / 100]
    chosen = min(near, key=lambda n: (rows[n]["simplicity"], -rows[n]["TAR_new"]))
    return {"selected": chosen, "best_by_TAR_new": best, "negative_security": False, "rows": rows}


def hypotheses(S: dict, boot: dict, selection: dict, bar: float, guard_pts: float) -> dict:
    """H5 to H8 of PREREGISTRATION_v2.md section 3."""
    out = {}
    p = boot["pairs"].get("crnn_cos - crnn_plda")
    out["H5"] = {"claim": "cosine beats PLDA on never-seen hardware (crnn_cos - crnn_plda > 0, 90 % device-bootstrap "
                          "interval above 0)", "value": p, "holds": bool(p and p["diff"] > 0 and p["p05"] > 0)}
    p = boot["pairs"].get("crnn_plda_adapt - crnn_cos")
    out["H6"] = {"claim": "adapted PLDA beats cosine on never-seen hardware (crnn_plda_adapt - crnn_cos > 0, interval "
                          "above 0)", "value": p, "holds": bool(p["diff"] > 0 and p["p05"] > 0) if p else None}
    if "crnn_plda_adapt" in S:
        d = _tar(S["crnn_plda_adapt"], "manytx") - _tar(S[REFERENCE], "manytx")
        out["H7"] = {"claim": f"adaptation costs at most {guard_pts:g} points of ManyTx-group TAR@1%FAR",
                     "value": d, "holds": bool(d >= -guard_pts / 100)}
    else:
        out["H7"] = {"claim": "adapted candidate dropped in development", "value": None, "holds": None}
    sel = selection.get("selected") or selection.get("fallback")
    a = _att(S[sel], "new_hardware")
    out["H8"] = {"claim": f"the selected system accepts at most {bar:.0%} of the strongest copies of never-seen hardware",
                 "system": sel, "value": a, "holds": bool(np.isfinite(a) and a <= bar)}
    return out


def load_folds(d: Path) -> list:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(d).glob("fold*.json"))]
