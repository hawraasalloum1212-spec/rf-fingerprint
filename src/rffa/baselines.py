"""Comparators scored on exactly the same trials, templates and quality check as the networks.

nonml   no machine learning (Zahraa nb 47): a template of the CFO-derotated log spectrum inside the band plus the median
        CFO; score = -(spectral distance / s1 + w * CFO distance / s2). w is chosen on training devices only.
        w = 0 is the spectrum template alone, a large w the CFO alone.
lda     hand-crafted measurements (the 94 of features.py, centered per receiver) + LDA embedding + cosine (Hawraa nb 03).
oracle  the literature CNN (models.OracleCNN), scored like the other networks (built in pipeline.py).
"""
from __future__ import annotations

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from . import metrics as M
from .backend import Family, NetView
from .features import cfo_khz, derotated_spectrum
from .signal import freq_axis_mhz
from .train import l2n

W_GRID = [0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 1e3]


class NonMLFamily:
    kind = "nonml"

    def __init__(self, ds, need_idx, band_mhz=8.5):
        self.name = "nonml"
        self.views, self.backends = [], []
        need_idx = np.unique(need_idx)
        f = freq_axis_mhz(ds.X.shape[1])
        self.band = np.abs(f) <= band_mhz
        spec, cfo = [], []
        for s in range(0, len(need_idx), 50000):
            c = ds.iq(need_idx[s:s + 50000])
            spec.append(derotated_spectrum(c)[:, self.band].astype(np.float32))
            cfo.append(cfo_khz(c).astype(np.float32))
        self.spec, self.cfo = np.concatenate(spec), np.concatenate(cfo)
        self._row = np.full(ds.N, -1, np.int64)
        self._row[need_idx] = np.arange(len(need_idx))
        self.w, self.s1, self.s2 = 1.0, 1.0, 1.0

    def _rows(self, idx):
        r = self._row[np.asarray(idx)]
        assert (r >= 0).all(), "nonml: packet not prepared"
        return r

    def parts(self, T_idx, Q):
        cache = {}
        for t in T_idx:
            if id(t) not in cache:
                r = self._rows(t)
                cache[id(t)] = (self.spec[r].mean(0), np.median(self.cfo[r]))
        Ts = np.stack([cache[id(t)][0] for t in T_idx])
        Tc = np.array([cache[id(t)][1] for t in T_idx])
        r = self._rows(Q.ravel()).reshape(Q.shape)
        qs = self.spec[r].mean(1)
        qc = np.median(self.cfo[r], 1)
        d_spec = np.sqrt(((qs - Ts) ** 2).mean(1))
        d_cfo = np.abs(qc - Tc)
        return d_spec, d_cfo

    def scores(self, T_idx, Q=None, new_vecs=None):
        d_spec, d_cfo = self.parts(T_idx, Q)
        return -(d_spec / self.s1 + self.w * d_cfo / self.s2)

    def tune(self, T_idx, Q, label):
        """Scale both distances by their spread on impostor trials, then pick w with the lowest EER (training devices)."""
        d_spec, d_cfo = self.parts(T_idx, Q)
        imp = label == 0
        self.s1, self.s2 = float(d_spec[imp].std() + 1e-9), float(d_cfo[imp].std() + 1e-9)
        res = {}
        for w in W_GRID:
            res[w] = M.eer(label, -(d_spec / self.s1 + w * d_cfo / self.s2))
        self.w = min(res, key=res.get)
        return {"chosen_w": self.w, "eer_by_w": {str(k): v for k, v in res.items()}}


def tuning_trials(ds, devs, rxs, days, per_link=10, seed=0):
    """Trials among training devices only (never test devices): template = first 10 packets of two earlier days at a
    receiver, queries from a later day at that receiver, impostors = other training devices."""
    rng = np.random.default_rng(seed)
    d_a, d_b, d_q = days
    T, Q, lab, need = [], [], [], []
    tmpl = {}
    for d in devs:
        for r in rxs:
            a, b, q = ds.cell(d, r, d_a), ds.cell(d, r, d_b), ds.cell(d, r, d_q)
            if len(a) >= 10 and len(b) >= 10 and len(q) >= 5:
                tmpl[(int(d), int(r))] = np.r_[a[:10], b[:10]]
    keys = list(tmpl)
    for (d, r) in keys:
        q = ds.cell(d, r, d_q)
        for i in rng.choice(q, min(per_link, len(q)), replace=False):
            T.append(tmpl[(d, r)]); Q.append([i]); lab.append(1)
        others = [k for k in keys if k[1] == r and k[0] != d]
        for _ in range(min(per_link, len(q))):
            o = others[rng.integers(len(others))]
            qq = ds.cell(o[0], r, d_q)
            T.append(tmpl[(d, r)]); Q.append([rng.choice(qq)]); lab.append(0)
    Q = np.asarray(Q, np.int64)
    need = np.unique(np.concatenate([Q.ravel()] + [t for t in tmpl.values()]))
    return T, Q, np.asarray(lab), need


def lda_view(ds, hw_norm, bank_idx, need_idx, name="lda") -> NetView:
    Fb = hw_norm.transform(np.asarray(ds.hw[bank_idx]), ds.rx[bank_idx])
    yb = ds.tx[bank_idx]
    lda = LinearDiscriminantAnalysis(n_components=min(len(np.unique(yb)) - 1, 64)).fit(Fb, yb)
    need_idx = np.unique(need_idx)
    Fn = hw_norm.transform(np.asarray(ds.hw[need_idx]), ds.rx[need_idx])
    emb = l2n(lda.transform(Fn)).astype(np.float32)
    return NetView(name, None, ds, need_idx, {}, emb=emb, rxm=np.zeros((len(ds.rx_names), emb.shape[1]), np.float32))


def lda_family(view):
    f = Family("lda", [view], ["cos"])
    f.name = "lda_cos"
    return f
