"""Embedding views and scoring back-ends.

NetView   the embeddings of one trained network for the packets a fold needs: centered per receiver (CRNN) with
          unlabeled reference traffic, then unit length (Hawraa nb 04 to 20).
PLDA      two-covariance PLDA after LDA and length normalisation; the score is a log-likelihood ratio that knows how
          many packets the template and the query hold (Hawraa nb 21, 24).
Family    several seeds of one network kind with one back-end; the family score is the mean of the member scores.
System    one family, or the mean of several families' standardised scores (the "average of CNN and CRNN" of Zahraa
          nb 65, standardised with calibration impostor scores so no genuine label is needed).
"""
from __future__ import annotations

import numpy as np
import scipy.linalg


def l2n(a):
    """Unit length along the last axis (the same as train.l2n; kept here so the back-ends need no torch)."""
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)


class NetView:
    def __init__(self, name: str, encoder, ds, need_idx: np.ndarray, ref_by_rx: dict, emb: np.ndarray | None = None,
                 rxm: np.ndarray | None = None):
        self.name, self.encoder = name, encoder
        need_idx = np.unique(np.asarray(need_idx, np.int64))
        if emb is None:
            ref = np.concatenate([v for v in ref_by_rx.values() if len(v)])
            allidx = np.unique(np.concatenate([need_idx, ref]))
            raw = encoder.embed_dataset(ds, allidx)
            D = raw.shape[1]
            rxm = np.zeros((len(ds.rx_names), D), np.float32)
            if encoder.center:
                pos = np.searchsorted(allidx, ref)
                for r, ii in ref_by_rx.items():
                    if len(ii):
                        rxm[r] = raw[np.searchsorted(allidx, ii)].mean(0)
            emb = raw[np.searchsorted(allidx, need_idx)]
            emb = l2n(emb - rxm[ds.rx[need_idx]]).astype(np.float32)
        self.idx = need_idx
        self.emb = emb
        self.rxm = rxm
        self.D = emb.shape[1]
        self._row = np.full(ds.N, -1, np.int64)
        self._row[need_idx] = np.arange(len(need_idx))

    def get(self, idx) -> np.ndarray:
        r = self._row[np.asarray(idx)]
        assert (r >= 0).all(), f"{self.name}: a packet was not embedded (add it to the needed set)"
        return self.emb[r]

    def embed_new(self, c, rx, hw=None) -> np.ndarray:
        """Embed packets that are not in the dataset (forged, filtered, through an RIS) the same way."""
        raw = self.encoder.embed_complex(c, rx, hw)
        return l2n(raw - self.rxm[np.asarray(rx)]).astype(np.float32)

    def save(self, path):
        np.savez(path, idx=self.idx.astype(np.int32), emb=self.emb.astype(np.float16), rxm=self.rxm)

    @staticmethod
    def load(path, name, encoder, ds):
        z = np.load(path)
        return NetView(name, encoder, ds, z["idx"].astype(np.int64), {}, emb=z["emb"].astype(np.float32), rxm=z["rxm"])


# ---------------------------------------------------------------------- PLDA
def _class_scatter(X, y):
    labs, inv, cnt = np.unique(y, return_inverse=True, return_counts=True)
    M = np.zeros((len(labs), X.shape[1]))
    np.add.at(M, inv, X)
    M /= cnt[:, None]
    R = X - M[inv]
    Sw = R.T @ R / max(1, len(X) - len(labs))
    Mc = M - M.mean(0)
    Sb = Mc.T @ Mc / max(1, len(labs) - 1)
    return Sw, Sb, cnt


class PLDA:
    def fit(self, E: np.ndarray, y: np.ndarray, dim: int = 96):
        E = E.astype(np.float64)
        self.mu = E.mean(0)
        X0 = E - self.mu
        D = X0.shape[1]
        Sw, Sb, _ = _class_scatter(X0, y)
        reg = 1e-4 * np.trace(Sw) / D
        lam, V = scipy.linalg.eigh(Sb, Sw + reg * np.eye(D))
        V = V[:, ::-1]
        self.P = np.eye(D) if dim >= D else V[:, :dim]
        phi = l2n(X0 @ self.P)
        self.mp = phi.mean(0)
        Z = phi - self.mp
        W2, B2, cnt = _class_scatter(Z, y)
        B2 = B2 - W2 / cnt.mean()
        r2 = 1e-6 * np.trace(W2) / Z.shape[1]
        psi, self.V = scipy.linalg.eigh(B2, W2 + r2 * np.eye(Z.shape[1]))
        self.psi = np.maximum(psi, 1e-6)
        return self

    def fit_adapted(self, E: np.ndarray, y: np.ndarray, E_enr: np.ndarray, y_enr: np.ndarray, dim: int = 96, alpha: float = 0.5):
        """PLDA whose statistics are moved towards the enrolled population (second study, PREREGISTRATION_v2.md).

        The LDA projection is the one learned on the training devices (E, y). In the projected, length-normalised space
        the mean, the within-device scatter and the between-device scatter are interpolated between the training devices
        and the enrollment packets of the enrolled devices (E_enr, y_enr, one class per device):
            stat = (1 - alpha) * training + alpha * enrolled.
        alpha = 0 is exactly fit(E, y, dim). Only enrollment packets are used, which an operator has at the point of use;
        no test-day packet and no impostor label enters."""
        assert 0.0 <= alpha <= 1.0, alpha
        E = E.astype(np.float64)
        self.mu = E.mean(0)
        X0 = E - self.mu
        D = X0.shape[1]
        Sw, Sb, _ = _class_scatter(X0, y)
        reg = 1e-4 * np.trace(Sw) / D
        lam, V = scipy.linalg.eigh(Sb, Sw + reg * np.eye(D))
        V = V[:, ::-1]
        self.P = np.eye(D) if dim >= D else V[:, :dim]
        phi = l2n(X0 @ self.P)
        phe = l2n((E_enr.astype(np.float64) - self.mu) @ self.P)
        self.mp = (1 - alpha) * phi.mean(0) + alpha * phe.mean(0)
        W_t, B_t, c_t = _class_scatter(phi - self.mp, y)
        W_e, B_e, c_e = _class_scatter(phe - self.mp, y_enr)
        W2 = (1 - alpha) * W_t + alpha * W_e
        B2 = (1 - alpha) * (B_t - W_t / c_t.mean()) + alpha * (B_e - W_e / c_e.mean())
        r2 = 1e-6 * np.trace(W2) / W2.shape[0]
        psi, self.V = scipy.linalg.eigh(B2, W2 + r2 * np.eye(W2.shape[0]))
        self.psi = np.maximum(psi, 1e-6)
        self.alpha = float(alpha)
        return self

    def basis(self, E: np.ndarray) -> np.ndarray:
        """Per-packet vectors in the PLDA basis (after LDA and length normalisation)."""
        return (l2n((E.astype(np.float64) - self.mu) @ self.P) - self.mp) @ self.V

    def llr(self, Bq: np.ndarray, A: np.ndarray, n1: np.ndarray, n2) -> np.ndarray:
        """Row-wise log-likelihood ratio 'same device' for query means Bq (n, d) against template means A (n, d)."""
        psi = self.psi[None]
        n1 = np.asarray(n1, float)[:, None]
        n2 = np.asarray(n2, float).reshape(-1, 1) * np.ones((len(Bq), 1))
        s1, s2, c = psi + 1.0 / n1, psi + 1.0 / n2, psi
        det = s1 * s2 - c ** 2
        L = -0.5 * (Bq ** 2 * s1 / det).sum(1) + (Bq * A * c / det).sum(1) - 0.5 * (A ** 2 * s2 / det).sum(1)
        L += 0.5 * (A ** 2 / s1).sum(1) + 0.5 * (Bq ** 2 / s2).sum(1)
        L -= 0.5 * (np.log(det) - np.log(s1) - np.log(s2)).sum(1)
        return L

    def state(self):
        return {"mu": self.mu, "P": self.P, "mp": self.mp, "V": self.V, "psi": self.psi}


def fit_plda(view: NetView, ds, bank_idx, dim: int) -> PLDA:
    return PLDA().fit(view.get(bank_idx), ds.tx[bank_idx], dim)


# ---------------------------------------------------------------------- scoring
def view_scores(view: NetView, backend, T_idx: list, Qvec: np.ndarray) -> np.ndarray:
    """Scores of n trials. T_idx: list of n template packet-index arrays. Qvec: (n, m, D) per-packet query vectors
    (unit length). The m query packets are averaged as embeddings first (Hawraa nb 20: better than averaging scores)."""
    uniq = {}
    for t in T_idx:
        key = id(t)
        if key not in uniq:
            uniq[key] = t
    if backend == "cos":
        cache = {k: l2n(view.get(t).mean(0)) for k, t in uniq.items()}
        T = np.stack([cache[id(t)] for t in T_idx])
        q = l2n(Qvec.mean(1))
        return (T * q).sum(1)
    plda: PLDA = backend
    cache = {k: plda.basis(view.get(t)).mean(0) for k, t in uniq.items()}
    A = np.stack([cache[id(t)] for t in T_idx])
    n1 = np.array([len(t) for t in T_idx])
    Bq = plda.basis(Qvec.reshape(-1, Qvec.shape[-1])).reshape(Qvec.shape[0], Qvec.shape[1], -1).mean(1)
    return plda.llr(Bq, A, n1, Qvec.shape[1])


def transformed_view(view: NetView, ds, idx_change: np.ndarray, transform, keep_idx: np.ndarray, chunk: int = 20000) -> NetView:
    """A copy of `view` in which the packets idx_change are replaced by transform(complex packets, rx) (an RIS, a band
    occlusion ...). Packets keep_idx keep their original embedding. The hardware measurements are recomputed from the
    transformed samples, so the CRNN's hardware branch sees what a receiver would measure."""
    from .features import hw_raw  # local import: features is numpy only

    idx_change = np.unique(idx_change)
    keep_idx = np.setdiff1d(np.unique(keep_idx), idx_change)
    out = []
    for s in range(0, len(idx_change), chunk):
        ii = idx_change[s:s + chunk]
        x = np.asarray(ds.X[ii], np.float64)
        c0 = x[..., 0] + 1j * x[..., 1]
        pw = (np.abs(c0) ** 2).mean(1)
        c = transform(ds.iq(ii), ds.rx[ii]).astype(np.complex64)
        hw = hw_raw(c / np.sqrt((np.abs(c) ** 2).mean(1, keepdims=True) + 1e-20), raw_power=pw) if view.encoder.kind == "crnn" else None
        out.append(view.embed_new(c, ds.rx[ii], hw))
    idx = np.r_[idx_change, keep_idx]
    emb = np.concatenate(out + [view.get(keep_idx)]) if len(keep_idx) else np.concatenate(out)
    o = np.argsort(idx)
    return NetView(view.name, view.encoder, ds, idx[o], {}, emb=emb[o], rxm=view.rxm)


class Family:
    def __init__(self, kind: str, views: list, backends: list, agg: str = "emb"):
        self.kind, self.views, self.backends, self.agg = kind, views, backends, agg
        self.name = f"{kind}_{'cos' if backends[0] == 'cos' else 'plda'}"

    def scores(self, T_idx, Q=None, new_vecs=None) -> np.ndarray:
        """agg = 'emb': the m query packets are averaged as embeddings; 'score': each packet is scored, scores averaged."""
        out = []
        for v, b in zip(self.views, self.backends):
            Qv = v.get(Q.ravel()).reshape(Q.shape[0], Q.shape[1], -1) if new_vecs is None else new_vecs[v.name]
            if self.agg == "score" and Qv.shape[1] > 1:
                out.append(np.mean([view_scores(v, b, T_idx, Qv[:, j:j + 1]) for j in range(Qv.shape[1])], 0))
            else:
                out.append(view_scores(v, b, T_idx, Qv))
        return np.mean(out, 0)


class System:
    """One family, or several families combined as the mean of standardised scores (stats from calibration impostors)."""

    def __init__(self, name: str, families: list):
        self.name, self.families = name, families
        self.stats = None

    @property
    def n_networks(self):
        return sum(len(f.views) for f in self.families)

    def set_stats(self, fam_cal_scores: list):
        self.stats = [(float(np.mean(s)), float(np.std(s) + 1e-9)) for s in fam_cal_scores]

    def rebind(self, views_by_name: dict) -> "System":
        """The same system (same back-ends, same PLDA) on other views of the same networks (RIS, occlusion, lockbox)."""
        fams = []
        for f in self.families:
            nf = Family(f.kind, [views_by_name[v.name] for v in f.views], f.backends, agg=f.agg)
            nf.name = f.name
            fams.append(nf)
        return System(self.name, fams)

    def combine(self, fam_scores: list) -> np.ndarray:
        if len(fam_scores) == 1:
            return fam_scores[0]
        assert self.stats is not None, "set_stats with calibration scores first"
        return np.mean([(s - m) / sd for s, (m, sd) in zip(fam_scores, self.stats)], 0)
