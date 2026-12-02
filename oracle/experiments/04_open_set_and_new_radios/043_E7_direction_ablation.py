"""E7. "DIRECTION ABLATION" (from the refusal-direction idea): project out the distance-drift directions

Stage E7 of the ORACLE authentication pipeline (stage 43 of 82 in run order).
Source: notebook cell(s) 55. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== E7. "DIRECTION ABLATION" (from the refusal-direction idea): project out the distance-drift directions =====================
# In each round, the drift directions are estimated ONLY from the enrolled recordings of the 15 registered radios:
# recording means minus their radio's mean -> top-k principal directions -> removed from every signal before LDA (P = I - V V^T).
# Same unknown-device protocol as E2/E6. k = 0 is the normal system.
assert "FrozenR" in globals(), "run E6 first"
class _Abl:
    def __init__(s, sc, Pp): s.sc0, s.Pp = sc, Pp
    def transform(s, Q): return s.sc0.transform(Q) @ s.Pp
class FrozenAbl(FrozenR):
    def __init__(self, ks, n, rep, k_abl):
        self.n, self.rep = n, rep; G = [feats(k, rep, n, max(1, n // 8)) for k in ks]; X = np.concatenate(G)
        y = np.concatenate([np.full(len(g), S2I[k[0]]) for g, k in zip(G, ks)]); sc0 = StandardScaler().fit(X)
        RM = [(sc0.transform(g).mean(0), S2I[k[0]]) for g, k in zip(G, ks) if len(g)]; rm = np.stack([r for r, _ in RM]); lab = np.array([l for _, l in RM])
        dev = np.stack([rm[i] - rm[lab == lab[i]].mean(0) for i in range(len(rm))])
        V = np.linalg.svd(dev - dev.mean(0), full_matrices=False)[2][:k_abl].T if k_abl else np.zeros((X.shape[1], 0))
        self.sc = _Abl(sc0, np.eye(X.shape[1]) - V @ V.T); Z = self.sc.transform(X)
        self.P = np.linalg.pinv(LDA_(solver="lsqr", shrinkage="auto").fit(Z, y).covariance_); self.mu = {c: Z[y == c].mean(0) for c in np.unique(y)}
R9 = []
for fname, rep_ in [("11 traits", repS), ("28 traits", "E6_28")]:
    for k_abl in [0, 1, 2, 3]:
        for n_ in [256, 512]:
            for h in tqdm(SER, desc=f"{fname} | remove {k_abl} | {n_}", leave=False):
                hi = S2I[h]; oc = np.arange(len(SER)) != hi; m = FrozenAbl([k for k in keys(D_GAL) if k[0] != h], n_, rep_, k_abl)
                yv, Sv, Dv = m.run(D_VAL); kv = yv != hi; yv, Sv, Dv = yv[kv], Sv[kv], Dv[kv]; iv = np.arange(len(yv))
                mkv = np.ones_like(Sv, bool); mkv[iv, yv] = False; mkv[:, hi] = False; tau = thr_for_far(Sv[mkv], 0.001); r = np.quantile(Dv[iv, yv], 0.99)
                yt, St, Dt = m.run(D_TEST); i = np.arange(len(yt)); kn = yt != hi; mk = np.ones_like(St, bool); mk[i, yt] = False
                for gn, A in [("no gate", St >= tau), ("gate 99 %", (St >= tau) & (Dt <= r))]:
                    U = A[~kn][:, oc]
                    R9.append(dict(features=fname, removed_directions=k_abl, packets=n_, gate=gn, attacker=h, known_GAR=A[i, yt][kn].mean() * 100,
                                   insider_FAR=A[kn][(mk & oc[None])[kn]].mean() * 100, unknown_FAR=U.mean() * 100, unknown_worst_target=U.mean(0).max() * 100,
                                   twin_rate=(A[~kn][:, a79].mean() * 100 if hi == a58 else A[~kn][:, a58].mean() * 100 if hi == a79 else np.nan)))
E7 = pd.DataFrame(R9); g = E7.groupby(["features", "packets", "gate", "removed_directions"], sort=False)
T7 = g[["known_GAR", "insider_FAR", "unknown_FAR"]].mean(); T7["fully_blocked"] = g["unknown_FAR"].apply(lambda s: int((s == 0).sum()))
T7["unknown_D58_as_D79"] = g.apply(lambda d: d[d.attacker == "3123D58"].twin_rate.iloc[0]); T7["unknown_D79_as_D58"] = g.apply(lambda d: d[d.attacker == "3123D79"].twin_rate.iloc[0])
print("=== E7. REMOVING THE DISTANCE DIRECTION(S) — unknown-device attack, 0.1 % val FAR, averaged over 16 attackers (%) ===")
print(T7.round(2).to_string())
print("check: '11 traits, removed 0' rows must match E2 / E6.")
E7.to_csv(os.path.join(WORK, "E7_direction_ablation.csv"))
