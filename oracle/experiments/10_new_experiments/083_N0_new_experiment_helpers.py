"""N0. Helpers for the new experiments E25-E27 (self-contained: they need only the six setup stages)

Defines the final system as one small class (standardize -> remove k learned drift directions -> Mahalanobis to the
class means with a Ledoit-Wolf covariance -> posterior + distance gate), the same open-set folds as E12/E18, and
one-recording enrollment of new radios. Optional: an ANCHOR radio, whose live fingerprint at the same distance is
subtracted from every window (a "relative" fingerprint, E26).
All new experiments use DEVELOPMENT data only (samples 0-8 M): the untouched data were already used by Z2 and E11-E23.
"""
import numpy as np, pandas as pd, os
from collections import defaultdict
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import LedoitWolf

repS = "channel-free (filter + all traits)"                       # the paper's S3 representation
SNR = lambda k: float(INFO[k]["snr_db"])
def thr_for_far(imp, far):
    s = np.sort(imp)[::-1]; k = int(np.floor(far * len(s))); return np.nextafter(s[k], np.inf) if k < len(s) else -np.inf
NSPLITS = {"paper split": ([2, 14, 26, 50, 62], [38], [8, 20, 32, 44, 56]),
           "confirmation split": ([8, 26, 44, 62], [32], [14, 20, 38, 50, 56])}
N_ENROLL_DIST = 26                                                 # new radios: ONE recording at 26 ft, run 1 (as E11/E12/E18)
NFOLDS = []                                                        # the same partitions as E12-E18: 4 new + 2 strangers per fold
for sd in range(5):
    perm = list(np.array(SER)[np.random.default_rng(100 + sd).permutation(len(SER))])
    for j in range(0, len(SER), 4):
        NFOLDS.append((perm[j:j + 4], [perm[(j + 4 + t) % len(SER)] for t in range(2)]))
N_OUT = os.path.join(WORK, "new_experiments"); os.makedirs(N_OUT, exist_ok=True)

class MV:
    """the final system with k drift directions (k = 0: none) and an optional anchor radio"""
    def __init__(self, ks, n, k_dirs=3, anchor=None, seed=0, cols=None):
        self.n, self.anchor, self.cols = n, anchor, (None if cols is None else list(cols))
        G = [(self.F(k, n, max(1, n // 8)), k) for k in ks]; G = [(g, k) for g, k in G if len(g)]
        X = np.concatenate([g for g, _ in G]); self.sc = StandardScaler().fit(X); d = X.shape[1]
        Zr = [(self.rel(self.sc.transform(g), k), S2I[k[0]]) for g, k in G]
        rm = np.stack([z.mean(0) for z, _ in Zr]); lab = np.array([c for _, c in Zr])
        dev = np.stack([rm[i] - rm[lab == lab[i]].mean(0) for i in range(len(rm))])
        self.V = np.linalg.svd(dev - dev.mean(0), full_matrices=False)[2][:k_dirs].T if k_dirs else np.zeros((d, 0))
        self.Pp = np.eye(d) - self.V @ self.V.T
        Zr = [(z @ self.Pp, c) for z, c in Zr]; self.cls = sorted({c for _, c in Zr})
        self.a = {c: np.concatenate([z for z, cc in Zr if cc == c]).mean(0) for c in self.cls}
        R = np.concatenate([z - self.a[c] for z, c in Zr]); self.C = LedoitWolf().fit(R).covariance_; self.P = np.linalg.pinv(self.C)
    def F(self, k, n=None, stride=None):
        """window-averaged traits of recording k (only the selected trait columns)"""
        A = feats(k, repS, n or self.n, stride)
        return A if self.cols is None else A[:, self.cols]
    def rel(self, Z, k):
        """subtract the anchor radio's live mean fingerprint at the same distance (same run if it exists)"""
        if self.anchor is None: return Z
        cand = [(self.anchor, k[1], k[2]), (self.anchor, k[1], 3 - k[2])]
        for ak in cand:
            if ak in FF:
                A = self.F(ak, self.n, max(1, self.n // 8))
                if len(A): return Z - self.sc.transform(A).mean(0)
        return Z + np.nan
    def project(self, k, n=None, stride=None):
        Q = self.F(k, n or self.n, stride)
        return self.rel(self.sc.transform(Q), k) @ self.Pp if len(Q) else np.zeros((0, len(self.Pp)))
    def enroll(self, h):
        ks = [k for k in keys([N_ENROLL_DIST], (1,)) if k[0] == h]
        Z = [self.rel(self.sc.transform(g), k) @ self.Pp for k in ks for g in [self.F(k, self.n, max(1, self.n // 8))] if len(g)]
        if not Z: return False
        self.a[S2I[h]] = np.concatenate(Z).mean(0); self.cls = sorted(set(self.cls) | {S2I[h]}); return True
    def score(self, Z):
        M = np.stack([self.a[c] for c in self.cls]); df = Z[:, None] - M[None]
        d2 = np.einsum("nci,ij,ncj->nc", df, self.P, df); L = -0.5 * d2; L -= L.max(1, keepdims=True); p = np.exp(L); p /= p.sum(1, keepdims=True)
        S = np.zeros((len(Z), len(SER))); S[:, self.cls] = p; D = np.full((len(Z), len(SER)), np.inf); D[:, self.cls] = d2
        return S, D
    def run(self, ds, exclude=(), stride=None):
        Y, S, D = [], [], []
        for k in keys(ds):
            if k[0] in exclude: continue
            Z = self.project(k, stride=stride)
            if not len(Z) or not np.isfinite(Z).all(): continue
            s, d_ = self.score(Z); S.append(s); D.append(d_); Y.append(np.full(len(Z), S2I[k[0]]))
        return np.concatenate(Y), np.concatenate(S), np.concatenate(D)
    def class_mean_of(self, h, ds):
        """a radio's mean cleaned fingerprint over its recordings at distances ds (used only to LABEL look-alikes)"""
        Z = [self.project(k) for k in keys(ds) if k[0] == h]; Z = [z for z in Z if len(z) and np.isfinite(z).all()]
        return np.concatenate(Z).mean(0) if Z else None
    def nearest(self, v, among):
        return min(among, key=lambda c: float((v - self.a[c]) @ self.P @ (v - self.a[c])))

def n_calibrate(m, val, exclude=(), far=0.001, gate=0.99, stride=None):
    """threshold at `far` registered-impostor FAR and the distance gate letting `gate` of genuine windows through, from validation"""
    yv, Sv, Dv = m.run(val, exclude, stride=stride); kv = np.isin(yv, m.cls); yv, Sv, Dv = yv[kv], Sv[kv], Dv[kv]; iv = np.arange(len(yv))
    mk = np.zeros_like(Sv, bool); mk[:, m.cls] = True; mk[iv, yv] = False
    return dict(y=yv, S=Sv, D=Dv, TH=max(thr_for_far(Sv[mk], far), np.nextafter(0, 1)), RAD=float(np.quantile(Dv[iv, yv], gate)))

def n_roles(m, gal, new, strangers, exclude=()):
    """who attacks whom: the stranger closest to each registered radio and the look-alike of each new radio (labels only)"""
    reg = list(m.cls); ni = [S2I[h] for h in new if S2I[h] in reg]
    close = {}
    for h in strangers:
        v = m.class_mean_of(h, gal)
        if v is not None: close[S2I[h]] = m.nearest(v, reg)
    look = {t: m.nearest(m.a[t], [o for o in reg if o != t]) for t in ni}
    ki = [c for c in reg if c not in ni and SER[c] not in exclude]
    return dict(reg=reg, ni=ni, ki=ki, si=[S2I[h] for h in strangers], close=close, look=look)

def n_groups(R):
    """(name, list of (true radio, claimed radio)) for every group reported"""
    return [("GAR known radios", [(c, c) for c in R["ki"]]), ("GAR new radios", [(c, c) for c in R["ni"]]),
            ("stranger -> any radio", [(h, t) for h in R["si"] for t in R["reg"]]),
            ("stranger -> closest radio", list(R["close"].items())),
            ("look-alike -> new radio", [(R["look"][t], t) for t in R["ni"]])]

def n_rate(y, A, pairs):
    """mean acceptance over (true, claim) pairs; A = boolean matrix decisions x claimed identity"""
    v = [A[y == r, t].mean() for r, t in pairs if (y == r).any()]
    return 100 * float(np.mean(v)) if v else np.nan

def n_pair_matrix(y, A):
    """acceptance rate of every (true radio r, claimed radio t), r != t (NaN where r never tested)"""
    M = np.full((len(SER), len(SER)), np.nan)
    for r in np.unique(y):
        M[r] = A[y == r].mean(0)
    np.fill_diagonal(M, np.nan); return M

TRAITS = [i for i, nm in enumerate(CF2_NAMES) if nm != "amp_compression"] if "CF2_NAMES" in globals() else None
print("N0 ready: new-experiment helpers |", len(NFOLDS), "folds per split | outputs in", N_OUT)
