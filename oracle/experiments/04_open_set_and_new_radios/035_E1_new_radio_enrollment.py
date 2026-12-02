"""E1. APPROVED NEW-RADIO ENROLLMENT WITHOUT REFITTING (leave-one-radio-out, S3 protocol)

Stage E1 of the ORACLE authentication pipeline (stage 35 of 82 in run order).
Source: notebook cell(s) 47. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== E1. APPROVED NEW-RADIO ENROLLMENT WITHOUT REFITTING (leave-one-radio-out, S3 protocol) =====================
# For each radio h: (1) the paper's S3 system is built WITHOUT h (threshold from 38 ft, claims among the 15 known radios);
# (2) h is checked as a stranger; (3) h is "approved" and enrolled by storing ONLY its mean fingerprint — scaler, covariance
# and threshold stay frozen (no retraining); (4) we test h, attacks on h, h as an impostor, and the 15 existing radios.
import copy
assert "ev" in globals(), "run P0 first"
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA_
repS, _, nS = cfg("S3"); _TR = {}
def tr(k):
    if k not in _TR: _TR[k] = feats(k, repS, nS, max(1, nS // 8))          # overlapping training windows, as in the paper
    return _TR[k]
class Frozen:
    """paper LDA (equal priors); a new radio is added by storing its mean only"""
    def __init__(self, ks):
        G = [tr(k) for k in ks]; X = np.concatenate(G); y = np.concatenate([np.full(len(g), S2I[k[0]]) for g, k in zip(G, ks)])
        self.sc = StandardScaler().fit(X); Z = self.sc.transform(X)
        self.P = np.linalg.pinv(LDA_(solver="lsqr", shrinkage="auto").fit(Z, y).covariance_)
        self.mu = {c: Z[y == c].mean(0) for c in np.unique(y)}
    def add(self, ks):
        G = [tr(k) for k in ks if len(tr(k))]; self.mu[S2I[ks[0][0]]] = self.sc.transform(np.concatenate(G)).mean(0); return self
    def proba(self, Q):
        cls = sorted(self.mu); M = np.stack([self.mu[c] for c in cls]); Z = self.sc.transform(Q)
        L = Z @ self.P @ M.T - 0.5 * np.einsum("ij,jk,ik->i", M, self.P, M)[None]
        L -= L.max(1, keepdims=True); p = np.exp(L); p /= p.sum(1, keepdims=True)
        out = np.zeros((len(Q), len(SER))); out[:, cls] = p; return out
def score(m, ds):
    Y, S = [], []
    for k in keys(ds):
        Q = feats(k, repS, nS)                                              # non-overlapping decision windows, as in the paper
        if len(Q): S.append(m.proba(Q)); Y.append(np.full(len(Q), S2I[k[0]]))
    return np.concatenate(Y), np.concatenate(S)
def tau_for(m, far, skip=None):
    y, S = score(m, D_VAL)
    if skip is not None: keep = y != skip; y, S = y[keep], S[keep]
    mk = np.ones_like(S, bool); mk[np.arange(len(y)), y] = False
    if skip is not None: mk[:, skip] = False
    return thr_for_far(S[mk], far)

ref = Frozen(keys(D_GAL)); yr, Sr = score(ref, D_TEST); ir = np.arange(len(yr)); mkr = np.ones_like(Sr, bool); mkr[ir, yr] = False
for far in [0.01, 0.001]:
    A = Sr >= tau_for(ref, far)
    print(f"check, all 16 fitted together @ {far*100:g} %: GAR {A[ir, yr].mean()*100:.2f}  FAR {A[mkr].mean()*100:.3f}   (paper S3: 98.52/0.745 and 95.57/0.113)")

BUDGETS = {"all 5 gallery distances, both runs": lambda h: [k for k in keys(D_GAL) if k[0] == h],
           "one distance (26 ft), both runs":    lambda h: [k for k in keys([26]) if k[0] == h],
           "one distance (26 ft), one run":      lambda h: [k for k in keys([26], (1,)) if k[0] == h]}
ROWS = []
for h in tqdm(SER, desc="new radio"):
    hi = S2I[h]; base = Frozen([k for k in keys(D_GAL) if k[0] != h]); yt, S0 = score(base, D_TEST); i = np.arange(len(yt)); old = yt != hi
    oc = np.arange(len(SER)) != hi
    for far in [0.01, 0.001]:
        t = tau_for(base, far, skip=hi); A0 = S0 >= t; mk = np.ones_like(A0, bool); mk[i, yt] = False
        before = dict(GAR=A0[i, yt][old].mean(), FAR=A0[old][(mk & oc[None])[old]].mean(), stranger=A0[~old].any(1).mean())
        for bn, bf in BUDGETS.items():
            m = copy.deepcopy(base).add(bf(h)); _, St = score(m, D_TEST); A = St >= t
            ROWS.append(dict(new_radio=h, target=f"{far*100:g} % val FAR", enrollment=bn,
                             stranger_accepted_before=before["stranger"] * 100,
                             new_GAR=A[~old, hi].mean() * 100,
                             attacks_on_new_accepted=A[old, hi].mean() * 100,
                             new_as_impostor=A[~old][mk[~old]].mean() * 100,
                             existing_GAR_before=before["GAR"] * 100, existing_GAR_after=A[i, yt][old].mean() * 100,
                             existing_FAR_before=before["FAR"] * 100, existing_FAR_after=A[old][(mk & oc[None])[old]].mean() * 100))
E1 = pd.DataFrame(ROWS); g = E1.groupby(["target", "enrollment"], sort=False)
T = g.mean(numeric_only=True); T.insert(2, "new_GAR_worst_radio", g["new_GAR"].min()); T.insert(4, "attacks_on_new_worst_radio", g["attacks_on_new_accepted"].max())
print("\n=== E1. ADDING AN APPROVED RADIO WITHOUT RETRAINING — S3 test, averaged over the 16 radios (%) ===")
print(T.round(2).to_string())
print("\nper radio (all 5 gallery distances, 0.1 % target):")
print(E1[(E1.target == "0.1 % val FAR") & (E1.enrollment.str.startswith("all"))][["new_radio", "stranger_accepted_before", "new_GAR", "attacks_on_new_accepted"]].round(2).to_string(index=False))
E1.to_csv(os.path.join(WORK, "E1_new_radio_enrollment.csv"))
