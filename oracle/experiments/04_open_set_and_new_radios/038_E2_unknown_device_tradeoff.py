"""E2. CAN WE BLOCK UNKNOWN DEVICES BETTER? decision length x distance-gate level (leave-one-radio-out)

Stage E2 of the ORACLE authentication pipeline (stage 38 of 82 in run order).
Source: notebook cell(s) 50. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== E2. CAN WE BLOCK UNKNOWN DEVICES BETTER? decision length x distance-gate level (leave-one-radio-out) =====================
# For each radio h: system built WITHOUT h (paper's S3 gallery, frozen LDA), threshold at 0.1 % val FAR from 38 ft (known radios only),
# gate = Mahalanobis distance to the claimed radio's mean must be within the radius that q of genuine 38 ft windows reach.
# h then attacks by claiming each registered identity (one claim at a time). Nothing is tuned on test.
assert "Frozen" in globals(), "run E1 first"
_TRN = {}
def trn(k, n):
    if (k, n) not in _TRN: _TRN[(k, n)] = feats(k, repS, n, max(1, n // 8))
    return _TRN[(k, n)]
class FrozenN:
    def __init__(self, ks, n):
        self.n = n; G = [trn(k, n) for k in ks]; X = np.concatenate(G); y = np.concatenate([np.full(len(g), S2I[k[0]]) for g, k in zip(G, ks)])
        self.sc = StandardScaler().fit(X); Z = self.sc.transform(X)
        self.P = np.linalg.pinv(LDA_(solver="lsqr", shrinkage="auto").fit(Z, y).covariance_); self.mu = {c: Z[y == c].mean(0) for c in np.unique(y)}
    def run(self, ds):
        cls = sorted(self.mu); M = np.stack([self.mu[c] for c in cls]); Y, S, D = [], [], []
        for k in keys(ds):
            Q = feats(k, repS, self.n)
            if not len(Q): continue
            Z = self.sc.transform(Q); df = Z[:, None] - M[None]; d = np.einsum("nci,ij,ncj->nc", df, self.P, df)
            L = Z @ self.P @ M.T - 0.5 * np.einsum("ij,jk,ik->i", M, self.P, M)[None]; L -= L.max(1, keepdims=True); p = np.exp(L); p /= p.sum(1, keepdims=True)
            s = np.zeros((len(Q), len(SER))); s[:, cls] = p; dd = np.full((len(Q), len(SER)), np.inf); dd[:, cls] = d
            S.append(s); D.append(dd); Y.append(np.full(len(Q), S2I[k[0]]))
        return np.concatenate(Y), np.concatenate(S), np.concatenate(D)
GATES = {"no gate": None, "gate 99 %": 0.99, "gate 99.5 %": 0.995, "gate 99.9 %": 0.999}
R4 = []
for n_ in [256, 512]:
    for h in tqdm(SER, desc=f"{n_} packets"):
        hi = S2I[h]; m = FrozenN([k for k in keys(D_GAL) if k[0] != h], n_); oc = np.arange(len(SER)) != hi
        yv, Sv, Dv = m.run(D_VAL); kv = yv != hi; yv, Sv, Dv = yv[kv], Sv[kv], Dv[kv]; iv = np.arange(len(yv))
        mkv = np.ones_like(Sv, bool); mkv[iv, yv] = False; mkv[:, hi] = False; tau = thr_for_far(Sv[mkv], 0.001); own = Dv[iv, yv]
        yt, St, Dt = m.run(D_TEST); i = np.arange(len(yt)); kn = yt != hi; mk = np.ones_like(St, bool); mk[i, yt] = False
        for gn, q in GATES.items():
            A = (St >= tau) & (np.ones_like(Dt, bool) if q is None else Dt <= np.quantile(own, q))
            U = A[~kn][:, oc]
            R4.append(dict(packets=n_, gate=gn, attacker=h, known_GAR=A[i, yt][kn].mean() * 100,
                           insider_FAR=A[kn][(mk & oc[None])[kn]].mean() * 100, unknown_FAR=U.mean() * 100,
                           unknown_worst_target=U.mean(0).max() * 100, genuine_attempts=int(kn.sum())))
E2 = pd.DataFrame(R4); g = E2.groupby(["packets", "gate"], sort=False)
T2 = g[["known_GAR", "insider_FAR", "unknown_FAR"]].mean()
T2["worst_twin_accepted"] = g["unknown_worst_target"].max(); T2["unknown_radios_fully_blocked"] = g["unknown_FAR"].apply(lambda s: int((s == 0).sum()))
T2["genuine_attempts"] = g["genuine_attempts"].mean().round()
print("=== E2. UNKNOWN-DEVICE ATTACK vs DECISION LENGTH and GATE — 0.1 % val FAR, averaged over 16 attackers (%) ===")
print(T2.round(2).to_string())
print("\nworst twin per setting (attacker -> easiest target rate):")
print(E2.pivot_table(index="attacker", columns=["packets", "gate"], values="unknown_worst_target").round(0).to_string())
E2.to_csv(os.path.join(WORK, "E2_unknown_device_tradeoff.csv"))
