"""E8. TWO NEW FINGERPRINTS TESTABLE ON ORACLE: (a) packet-to-packet JITTER, (b) each radio's own DRIFT TRAJECTORY

Stage E8 of the ORACLE authentication pipeline (stage 44 of 82 in run order).
Source: notebook cell(s) 56. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== E8. TWO NEW FINGERPRINTS TESTABLE ON ORACLE: (a) packet-to-packet JITTER, (b) each radio's own DRIFT TRAJECTORY =====================
# (a) Jitter: today each decision keeps only the AVERAGE of each trait over the 256 packets and throws away how much it wobbles.
#     Two radios with the same average can wobble differently (oscillator / amplifier stability). Features = average + spread (22).
# (b) Trajectory: each radio's fingerprint moves with signal quality (SNR) in its OWN way (like E(king) - E(man) in the slides, but per radio).
#     From its enrolled recordings we fit  fingerprint(SNR) = a_radio + b_radio * SNR,  then compare a signal with where the CLAIMED radio
#     should be at the signal's measured SNR. "shared drift" = one slope for all radios (control); "own drift" = each radio's own slope.
# Same unknown-device protocol as E2/E6/E7 (leave-one-radio-out, 0.1 % val FAR from 38 ft, gate 99 % of genuine 38 ft windows).
assert "FrozenR" in globals(), "run E6 first"
def f_meanstd(rep):
    def f(k, n, st=None):
        fs, sl = REPS[rep]; A = FF[k][fs].astype(np.float64); A = A if sl is None else A[:, sl]
        st = st or n; s = np.arange(0, len(A) - n + 1, st)
        if not len(s): return np.zeros((0, 2 * A.shape[1]))
        m0 = A.mean(0); A = A - m0                                           # shift for a numerically stable spread (does not change it)
        c1 = np.r_[np.zeros((1, A.shape[1])), np.cumsum(A, 0)]; c2 = np.r_[np.zeros((1, A.shape[1])), np.cumsum(A ** 2, 0)]
        mu = (c1[s + n] - c1[s]) / n; var = np.maximum((c2[s + n] - c2[s]) / n - mu ** 2, 1e-20)
        return np.c_[mu + m0, 0.5 * np.log(var)]                              # [average of each trait, log spread of each trait]
    return f
class FrozenF(FrozenN):
    """paper LDA on any window-feature function f(k, n, stride)"""
    def __init__(self, ks, n, f):
        self.n, self.f = n, f; G = [f(k, n, max(1, n // 8)) for k in ks]; X = np.concatenate(G)
        y = np.concatenate([np.full(len(g), S2I[k[0]]) for g, k in zip(G, ks)])
        self.sc = StandardScaler().fit(X); Z = self.sc.transform(X)
        self.P = np.linalg.pinv(LDA_(solver="lsqr", shrinkage="auto").fit(Z, y).covariance_); self.mu = {c: Z[y == c].mean(0) for c in np.unique(y)}
    def run(self, ds):
        cls = sorted(self.mu); M = np.stack([self.mu[c] for c in cls]); Y, S, D = [], [], []
        for k in keys(ds):
            Q = self.f(k, self.n)
            if not len(Q): continue
            Z = self.sc.transform(Q); df = Z[:, None] - M[None]; d = np.einsum("nci,ij,ncj->nc", df, self.P, df)
            L = Z @ self.P @ M.T - 0.5 * np.einsum("ij,jk,ik->i", M, self.P, M)[None]; L -= L.max(1, keepdims=True); p = np.exp(L); p /= p.sum(1, keepdims=True)
            s = np.zeros((len(Q), len(SER))); s[:, cls] = p; dd = np.full((len(Q), len(SER)), np.inf); dd[:, cls] = d
            S.append(s); D.append(dd); Y.append(np.full(len(Q), S2I[k[0]]))
        return np.concatenate(Y), np.concatenate(S), np.concatenate(D)
class Traj:
    """fingerprint(SNR) = a_c + b_c * SNR per radio, fitted on its enrolled recordings; shared residual covariance; SNR measured from the signal"""
    def __init__(self, ks, n, rep, own):
        self.n, self.rep = n, rep; snr = lambda k: float(INFO[k]["snr_db"])
        G = [(feats(k, rep, n, max(1, n // 8)), k) for k in ks]; G = [(g, k) for g, k in G if len(g) and np.isfinite(snr(k))]
        self.sc = StandardScaler().fit(np.concatenate([g for g, _ in G]))
        recs = [(self.sc.transform(g), S2I[k[0]], snr(k)) for g, k in G]; self.cls = sorted({c for _, c, _ in recs})
        per = {c: (np.stack([z.mean(0) for z, cc, _ in recs if cc == c]), np.array([s for _, cc, s in recs if cc == c])) for c in self.cls}
        num = sum(((s - s.mean())[:, None] * (M - M.mean(0))).sum(0) for M, s in per.values()); den = sum(((s - s.mean()) ** 2).sum() for _, s in per.values())
        bg = num / den; self.a, self.b = {}, {}
        for c, (M, s) in per.items():
            sc_ = s - s.mean(); bc = ((sc_[:, None] * (M - M.mean(0))).sum(0) / max((sc_ ** 2).sum(), 1e-9)) if own else bg
            self.b[c] = bc; self.a[c] = M.mean(0) - bc * s.mean()
        R = np.concatenate([z - (self.a[c] + self.b[c] * s) for z, c, s in recs]); self.P = np.linalg.pinv(LedoitWolf().fit(R).covariance_)
    def run(self, ds):
        Y, S, D = [], [], []
        for k in keys(ds):
            Q = feats(k, self.rep, self.n); s = float(INFO[k]["snr_db"])
            if not len(Q) or not np.isfinite(s): continue
            Z = self.sc.transform(Q); M = np.stack([self.a[c] + self.b[c] * s for c in self.cls]); df = Z[:, None] - M[None]
            d = np.einsum("nci,ij,ncj->nc", df, self.P, df); L = -0.5 * d; L -= L.max(1, keepdims=True); p = np.exp(L); p /= p.sum(1, keepdims=True)
            ss = np.zeros((len(Q), len(SER))); ss[:, self.cls] = p; dd = np.full((len(Q), len(SER)), np.inf); dd[:, self.cls] = d
            S.append(ss); D.append(dd); Y.append(np.full(len(Q), S2I[k[0]]))
        return np.concatenate(Y), np.concatenate(S), np.concatenate(D)
VARIANTS8 = {"baseline: 11 trait averages (paper)": lambda ks, n: FrozenR(ks, n, repS),
             "(a) jitter: averages + spreads (22)": lambda ks, n: FrozenF(ks, n, f_meanstd(repS)),
             "(b) trajectory, shared drift (control)": lambda ks, n: Traj(ks, n, repS, own=False),
             "(b) trajectory, each radio's own drift": lambda ks, n: Traj(ks, n, repS, own=True)}
a58, a79 = S2I["3123D58"], S2I["3123D79"]; R10 = []
for vname, make in VARIANTS8.items():
    for n_ in [256, 512]:
        for h in tqdm(SER, desc=f"{vname[:28]} | {n_}", leave=False):
            hi = S2I[h]; oc = np.arange(len(SER)) != hi; m = make([k for k in keys(D_GAL) if k[0] != h], n_)
            yv, Sv, Dv = m.run(D_VAL); kv = yv != hi; yv, Sv, Dv = yv[kv], Sv[kv], Dv[kv]; iv = np.arange(len(yv))
            mkv = np.ones_like(Sv, bool); mkv[iv, yv] = False; mkv[:, hi] = False; tau = thr_for_far(Sv[mkv], 0.001); r = np.quantile(Dv[iv, yv], 0.99)
            if tau <= 0: tau = np.nextafter(0, 1)                                  # saturated probabilities: never accept a score of exactly 0
            yt, St, Dt = m.run(D_TEST); i = np.arange(len(yt)); kn = yt != hi; mk = np.ones_like(St, bool); mk[i, yt] = False
            for gn, A in [("no gate", St >= tau), ("gate 99 %", (St >= tau) & (Dt <= r))]:
                U = A[~kn][:, oc]
                R10.append(dict(method=vname, packets=n_, gate=gn, attacker=h, known_GAR=A[i, yt][kn].mean() * 100,
                                insider_FAR=A[kn][(mk & oc[None])[kn]].mean() * 100, unknown_FAR=U.mean() * 100, unknown_worst_target=U.mean(0).max() * 100,
                                twin_rate=(A[~kn][:, a79].mean() * 100 if hi == a58 else A[~kn][:, a58].mean() * 100 if hi == a79 else np.nan)))
E8 = pd.DataFrame(R10); g = E8.groupby(["packets", "gate", "method"], sort=False)
T8 = g[["known_GAR", "insider_FAR", "unknown_FAR"]].mean(); T8["fully_blocked"] = g["unknown_FAR"].apply(lambda s: int((s == 0).sum()))
T8["unknown_D58_as_D79"] = g.apply(lambda d: d[d.attacker == "3123D58"].twin_rate.iloc[0]); T8["unknown_D79_as_D58"] = g.apply(lambda d: d[d.attacker == "3123D79"].twin_rate.iloc[0])
print("=== E8. JITTER and OWN-DRIFT-TRAJECTORY fingerprints — unknown-device attack, 0.1 % val FAR, averaged over 16 attackers (%) ===")
print(T8.round(2).to_string())
print("check: 'baseline' rows must match E2 (256 no gate: 95.50 / 0.12 / 4.92 ; 256 gate 99 %: 89.13 / 0.05 / 1.91)")
E8.to_csv(os.path.join(WORK, "E8_jitter_trajectory.csv"))
