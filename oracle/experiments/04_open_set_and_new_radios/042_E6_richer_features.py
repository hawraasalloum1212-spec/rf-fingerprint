"""E6. RICHER RF REPRESENTATION vs THE UNKNOWN-DEVICE ATTACK (leave-one-radio-out, same protocol as E2)

Stage E6 of the ORACLE authentication pipeline (stage 42 of 82 in run order).
Source: notebook cell(s) 54. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== E6. RICHER RF REPRESENTATION vs THE UNKNOWN-DEVICE ATTACK (leave-one-radio-out, same protocol as E2) =====================
# Uses measurements the receiver ALREADY extracted per packet (cached), never combined before:
#   cf2 = the 11 traits | cf = 17 v1 traits (CFO, LO leakage, drifts, kurtosis, pilot amp, IQ imbalance in 4 frequency bands)
#   raw = 16 raw-burst traits (taken BEFORE the channel filter -> also carry channel/distance information; flagged)
assert "FrozenN" in globals(), "run E2 first"
for k in KEYS:
    d = FF[k]; assert len(d["cf2"]) == len(d["cf"]) == len(d["raw"]), k
    if "cf2cf" not in d: d["cf2cf"] = np.nan_to_num(np.concatenate([d["cf2"], d["cf"]], 1)).astype(np.float32)
    if "cf2cfraw" not in d: d["cf2cfraw"] = np.nan_to_num(np.concatenate([d["cf2"], d["cf"], d["raw"]], 1)).astype(np.float32)
FSETS = {"11 traits (paper)": repS, "28 = 11 + 17 v1 traits": "E6_28", "44 = 28 + 16 raw-burst (channel-dependent)": "E6_44"}
REPS["E6_28"] = ("cf2cf", None); REPS["E6_44"] = ("cf2cfraw", None)
class FrozenR(FrozenN):
    def __init__(self, ks, n, rep):
        self.n, self.rep = n, rep; G = [feats(k, rep, n, max(1, n // 8)) for k in ks]; X = np.concatenate(G)
        y = np.concatenate([np.full(len(g), S2I[k[0]]) for g, k in zip(G, ks)])
        self.sc = StandardScaler().fit(X); Z = self.sc.transform(X)
        self.P = np.linalg.pinv(LDA_(solver="lsqr", shrinkage="auto").fit(Z, y).covariance_); self.mu = {c: Z[y == c].mean(0) for c in np.unique(y)}
    def run(self, ds):
        cls = sorted(self.mu); M = np.stack([self.mu[c] for c in cls]); Y, S, D = [], [], []
        for k in keys(ds):
            Q = feats(k, self.rep, self.n)
            if not len(Q): continue
            Z = self.sc.transform(Q); df = Z[:, None] - M[None]; d = np.einsum("nci,ij,ncj->nc", df, self.P, df)
            L = Z @ self.P @ M.T - 0.5 * np.einsum("ij,jk,ik->i", M, self.P, M)[None]; L -= L.max(1, keepdims=True); p = np.exp(L); p /= p.sum(1, keepdims=True)
            s = np.zeros((len(Q), len(SER))); s[:, cls] = p; dd = np.full((len(Q), len(SER)), np.inf); dd[:, cls] = d
            S.append(s); D.append(dd); Y.append(np.full(len(Q), S2I[k[0]]))
        return np.concatenate(Y), np.concatenate(S), np.concatenate(D)
a58, a79 = S2I["3123D58"], S2I["3123D79"]; R8 = []
for fname, rep_ in FSETS.items():
    for n_ in [256, 512]:
        for h in tqdm(SER, desc=f"{fname[:12]} | {n_}"):
            hi = S2I[h]; oc = np.arange(len(SER)) != hi; m = FrozenR([k for k in keys(D_GAL) if k[0] != h], n_, rep_)
            yv, Sv, Dv = m.run(D_VAL); kv = yv != hi; yv, Sv, Dv = yv[kv], Sv[kv], Dv[kv]; iv = np.arange(len(yv))
            mkv = np.ones_like(Sv, bool); mkv[iv, yv] = False; mkv[:, hi] = False; tau = thr_for_far(Sv[mkv], 0.001); r = np.quantile(Dv[iv, yv], 0.99)
            yt, St, Dt = m.run(D_TEST); i = np.arange(len(yt)); kn = yt != hi; mk = np.ones_like(St, bool); mk[i, yt] = False
            for gn, A in [("no gate", St >= tau), ("gate 99 %", (St >= tau) & (Dt <= r))]:
                U = A[~kn][:, oc]
                R8.append(dict(features=fname, packets=n_, gate=gn, attacker=h, known_GAR=A[i, yt][kn].mean() * 100,
                               insider_FAR=A[kn][(mk & oc[None])[kn]].mean() * 100, unknown_FAR=U.mean() * 100, unknown_worst_target=U.mean(0).max() * 100,
                               twin_rate=(A[~kn][:, a79].mean() * 100 if hi == a58 else A[~kn][:, a58].mean() * 100 if hi == a79 else np.nan)))
E6 = pd.DataFrame(R8); g = E6.groupby(["features", "packets", "gate"], sort=False)
T6 = g[["known_GAR", "insider_FAR", "unknown_FAR"]].mean(); T6["worst_twin"] = g["unknown_worst_target"].max()
T6["fully_blocked"] = g["unknown_FAR"].apply(lambda s: int((s == 0).sum()))
T6["unknown_D58_as_D79"] = g.apply(lambda d: d[d.attacker == "3123D58"].twin_rate.iloc[0]); T6["unknown_D79_as_D58"] = g.apply(lambda d: d[d.attacker == "3123D79"].twin_rate.iloc[0])
print("=== E6. RICHER REPRESENTATION — unknown-device attack, 0.1 % val FAR, averaged over 16 attackers (%) ===")
print(T6.round(2).to_string())
print("\ncheck: the '11 traits' rows must match E2 (256 no gate: 95.50 / 0.12 / 4.92 ; 256 gate 99 %: 89.13 / 0.05 / 1.91)")
E6.to_csv(os.path.join(WORK, "E6_richer_features.csv"))
