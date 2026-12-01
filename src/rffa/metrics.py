"""Verification metrics, operating points and uncertainty (device bootstrap, paired fold differences)."""
from __future__ import annotations

import numpy as np
from scipy import stats


def roc(label, score):
    """False-accept and true-accept rates at every distinct threshold (accept when score >= threshold)."""
    label = np.asarray(label).astype(bool)
    score = np.asarray(score, np.float64)
    order = np.argsort(-score, kind="mergesort")
    s, y = score[order], label[order]
    tp = np.cumsum(y)
    fp = np.cumsum(~y)
    last = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]
    P, N = max(y.sum(), 1), max((~y).sum(), 1)
    tpr = np.r_[0.0, tp[last] / P]
    fpr = np.r_[0.0, fp[last] / N]
    return fpr, tpr


def eer(label, score) -> float:
    fpr, tpr = roc(label, score)
    fnr = 1 - tpr
    i = int(np.argmin(np.abs(fnr - fpr)))
    # linear interpolation between the two points around the crossing
    if i + 1 < len(fpr) and (fnr[i] - fpr[i]) * (fnr[i + 1] - fpr[i + 1]) < 0:
        a = (fnr[i] - fpr[i]) / ((fnr[i] - fpr[i]) - (fnr[i + 1] - fpr[i + 1]))
        return float(fpr[i] + a * (fpr[i + 1] - fpr[i]))
    return float((fpr[i] + fnr[i]) / 2)


def tar_at_far(label, score, far: float) -> float:
    fpr, tpr = roc(label, score)
    return float(np.interp(far, fpr, tpr))


def auc(label, score) -> float:
    label = np.asarray(label).astype(bool)
    if label.all() or (~label).all():
        return float("nan")
    r = stats.rankdata(score)
    n1 = label.sum()
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * (~label).sum()))


def threshold_at_far(impostor_scores, far: float) -> float:
    """Threshold that accepts a fraction `far` of the given impostor scores."""
    return float(np.quantile(np.asarray(impostor_scores, np.float64), 1 - far))


def op_point(label, score, thr) -> dict:
    label = np.asarray(label).astype(bool)
    acc = np.asarray(score) >= thr
    tar = float(acc[label].mean()) if label.any() else float("nan")
    far = float(acc[~label].mean()) if (~label).any() else float("nan")
    return {"TAR": tar, "FRR": 1 - tar, "FAR": far, "balanced_accuracy": (tar + 1 - far) / 2}


def summary(label, score) -> dict:
    label = np.asarray(label)
    ok = np.isfinite(score)
    label, score = label[ok], np.asarray(score)[ok]
    if len(np.unique(label)) < 2:
        return {"EER": float("nan"), "TAR@1%FAR": float("nan"), "TAR@0.1%FAR": float("nan"), "AUC": float("nan"),
                "n_genuine": int(label.sum()), "n_impostor": int((label == 0).sum())}
    return {"EER": eer(label, score), "TAR@1%FAR": tar_at_far(label, score, 0.01), "TAR@0.1%FAR": tar_at_far(label, score, 0.001),
            "AUC": auc(label, score), "n_genuine": int(label.sum()), "n_impostor": int((label == 0).sum())}


def device_bootstrap(label, score, claim, n_boot=1000, seed=0, stat=eer):
    """90% interval of a statistic when the claimed devices are resampled with replacement (all their trials move together)."""
    label, score, claim = np.asarray(label), np.asarray(score), np.asarray(claim)
    ok = np.isfinite(score)
    label, score, claim = label[ok], score[ok], claim[ok]
    devs = np.unique(claim)
    groups = {d: np.flatnonzero(claim == d) for d in devs}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(devs, len(devs), replace=True)
        idx = np.concatenate([groups[d] for d in pick])
        if len(np.unique(label[idx])) == 2:
            vals.append(stat(label[idx], score[idx]))
    v = np.asarray(vals)
    return {"mean": float(v.mean()), "p05": float(np.quantile(v, 0.05)), "p95": float(np.quantile(v, 0.95)), "n": int(len(v))}


def paired_device_bootstrap(label, score_a, score_b, claim, n_boot=1000, seed=0, stat=eer):
    """Interval of stat(b) - stat(a) on the same trials, devices resampled together."""
    label, sa, sb, claim = map(np.asarray, (label, score_a, score_b, claim))
    ok = np.isfinite(sa) & np.isfinite(sb)
    label, sa, sb, claim = label[ok], sa[ok], sb[ok], claim[ok]
    devs = np.unique(claim)
    groups = {d: np.flatnonzero(claim == d) for d in devs}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[d] for d in rng.choice(devs, len(devs), replace=True)])
        if len(np.unique(label[idx])) == 2:
            diffs.append(stat(label[idx], sb[idx]) - stat(label[idx], sa[idx]))
    d = np.asarray(diffs)
    return {"diff": float(stat(label, sb) - stat(label, sa)), "p05": float(np.quantile(d, 0.05)), "p95": float(np.quantile(d, 0.95)),
            "share_b_better": float((d < 0).mean())}


def paired_folds(values_a, values_b) -> dict:
    """Per-fold differences b - a: mean, folds where b is lower, paired t test p-value."""
    a, b = np.asarray(values_a, float), np.asarray(values_b, float)
    d = b - a
    p = float(stats.ttest_rel(b, a).pvalue) if len(d) > 1 and np.std(d) > 0 else float("nan")
    return {"mean_diff": float(d.mean()), "folds_b_lower": int((d < 0).sum()), "n_folds": int(len(d)), "p_paired_t": p,
            "per_fold": d.round(5).tolist()}
