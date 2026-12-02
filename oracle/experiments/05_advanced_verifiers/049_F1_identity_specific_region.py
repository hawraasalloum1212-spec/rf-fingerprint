"""F1. IDENTITY-SPECIFIC ACCEPTANCE REGION ("is this signal shaped like D79's OWN variation?")

Stage F1 of the ORACLE authentication pipeline (stage 49 of 82 in run order).
Source: notebook cell(s) 65. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== F1. IDENTITY-SPECIFIC ACCEPTANCE REGION ("is this signal shaped like D79's OWN variation?") =====================
# Why: E5b showed D58 and D79 ARE separable (AUC 1.00 at every distance; cfo_cp alone 1.00). Yet an unknown D58 passes as D79,
# because today's gate uses ONE pooled covariance: the radius is wide enough for the most drifting radio of all 15, so it is far too
# generous for a stable radio like D79. Here the gate uses the CLAIMED radio's own covariance (from its enrollment recordings,
# shrunk 50/50 toward the pooled one so it stays stable). Claim probabilities are unchanged -> the effect of the gate alone is measured.
# Fixed in advance: shrinkage 0.5, gate radius = 99 % of genuine validation windows (one radius for all identities).
# Reports: operating point (gate 99 %), AT-THE-SAME-GAR comparison (gate swept), and paired recording-bootstrap 95 % CIs vs baseline.
assert "M10" in globals(), "run E10 (v2) first"
class M11(M10):
    """M10 + per-identity covariance for the gate (lam = weight of the pooled covariance)"""
    def __init__(self, ks, n, both, lam=0.5):
        super().__init__(ks, n, both); self.pooled_gate = lam is None
        G = [(feats(k, repS, n, max(1, n // 8)), k) for k in ks]; G = [(g, k) for g, k in G if len(g) and np.isfinite(SNR(k))]
        res = {c: [] for c in self.cls}
        for g, k in G:
            c = S2I[k[0]]; res[c].append(self.sc.transform(g) @ self.Pp - (self.a[c] + self.b * SNR(k)))
        Cp = LedoitWolf().fit(np.concatenate([np.concatenate(v) for v in res.values()])).covariance_
        self.Pc = {c: (self.P if lam is None else np.linalg.pinv((1 - lam) * LedoitWolf().fit(np.concatenate(v)).covariance_ + lam * Cp)) for c, v in res.items()}
    def run(self, ds):
        Y, S, D, R = [], [], [], []
        for k in keys(ds):
            Q = feats(k, repS, self.n); s = SNR(k)
            if not len(Q) or not np.isfinite(s): continue
            Z = self.sc.transform(Q) @ self.Pp; M = np.stack([self.a[c] + self.b * s for c in self.cls]); df = Z[:, None] - M[None]
            d2 = np.einsum("nci,ij,ncj->nc", df, self.P, df); L = -0.5 * d2; L -= L.max(1, keepdims=True); p = np.exp(L); p /= p.sum(1, keepdims=True)
            dc = np.stack([np.einsum("ni,ij,nj->n", df[:, j], self.Pc[c], df[:, j]) for j, c in enumerate(self.cls)], 1)
            ss = np.zeros((len(Q), len(SER))); ss[:, self.cls] = p; dd = np.full((len(Q), len(SER)), np.inf); dd[:, self.cls] = dc
            S.append(ss); D.append(dd); Y.append(np.full(len(Q), S2I[k[0]])); R += [f"{k[0]}|{k[1]}|{k[2]}"] * len(Q)
        return np.concatenate(Y), np.concatenate(S), np.concatenate(D), np.array(R)
SPLITS = {"paper split": ([2, 14, 26, 50, 62], [38], [8, 20, 32, 44, 56]), "confirmation split": ([8, 26, 44, 62], [32], [14, 20, 38, 50, 56])}
METHODS11 = {"baseline (paper)": (False, None), "both together": (True, None),
             "baseline + identity gate": (False, 0.5), "both together + identity gate": (True, 0.5)}
QS = [0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999, 0.9999, None]
a58, a79 = S2I["3123D58"], S2I["3123D79"]; TWIN_OF = {a58: a79, a79: a58}; AGG, WIN = [], []
for sname, (gal, val, tst) in SPLITS.items():
    for n_ in [256, 512]:
        for h in tqdm(SER, desc=f"F1 {sname[:5]} | {n_}", leave=False):
            hi = S2I[h]; oc = np.arange(len(SER)) != hi; enr = [k for k in keys(gal) if k[0] != h]
            try:
                ref = M10(enr, n_, False); Gh = [g for g in (feats(k, repS, n_, max(1, n_ // 8)) for k in keys(gal) if k[0] == h) if len(g)]
                zh = ref.sc.transform(np.concatenate(Gh)).mean(0)
            except ValueError: continue
            dist = {c: float((zh - ref.a[c]) @ ref.P @ (zh - ref.a[c])) for c in ref.cls}; nn1 = min(dist, key=dist.get)   # labelling only
            for mname, (both, lam) in METHODS11.items():
                m = M11(enr, n_, both, lam)
                try: yv, Sv, Dv, _ = m.run(val); yt, St, Dt, Rt = m.run(tst)
                except ValueError: continue
                kv = yv != hi; yv, Sv, Dv = yv[kv], Sv[kv], Dv[kv]; iv = np.arange(len(yv))
                mkv = np.ones_like(Sv, bool); mkv[iv, yv] = False; mkv[:, hi] = False; tau = thr_for_far(Sv[mkv], 0.001)
                if tau <= 0: tau = np.nextafter(0, 1)
                own = Dv[iv, yv]; i = np.arange(len(yt)); kn = yt != hi
                if not (~kn).any() or not kn.any(): continue
                for q in QS:
                    A = (St >= tau) & (Dt <= (np.inf if q is None else np.quantile(own, q))); Ah = A[~kn]
                    AGG.append(dict(split=sname, packets=n_, method=mname, gate="no gate" if q is None else f"{q*100:g} %", attacker=h,
                                    known_GAR=A[i, yt][kn].mean() * 100, insider_FAR=A[kn][(np.arange(len(SER))[None] != yt[kn][:, None]) & oc[None]].mean() * 100,
                                    unknown_FAR=Ah[:, oc].mean() * 100, lookalike_closest1=Ah[:, nn1].mean() * 100,
                                    twin=Ah[:, TWIN_OF[hi]].mean() * 100 if hi in TWIN_OF else np.nan))
                    if q == 0.99:
                        for r_, a1, au in zip(Rt[~kn], Ah[:, nn1], Ah[:, oc].mean(1)):
                            WIN.append(dict(split=sname, packets=n_, method=mname, rec=r_, lookalike1=float(a1), unknown=float(au)))
F1 = pd.DataFrame(AGG); W1 = pd.DataFrame(WIN)
OP = F1[F1.gate == "99 %"].groupby(["split", "packets", "method"], sort=False)[["known_GAR", "insider_FAR", "unknown_FAR", "lookalike_closest1", "twin"]].mean()
print("=== F1 (a). OPERATING POINT — gate 99 %, 0.1 % val FAR, averaged over 16 unknown attackers (%) ===")
print(OP.round(2).to_string())
C = F1.groupby(["split", "packets", "method", "gate"], sort=False)[["known_GAR", "unknown_FAR", "lookalike_closest1"]].mean().reset_index(); OUT = []
for (sn, n_, mn), c in C.groupby(["split", "packets", "method"], sort=False):
    c = c.sort_values("known_GAR"); row = dict(split=sn, packets=n_, method=mn)
    for t in [84, 86, 88, 90, 92]:
        ok = c.known_GAR.min() <= t <= c.known_GAR.max()
        row[f"unknown@{t}"] = np.interp(t, c.known_GAR, c.unknown_FAR) if ok else np.nan
        row[f"lookalike1@{t}"] = np.interp(t, c.known_GAR, c.lookalike_closest1) if ok else np.nan
    OUT.append(row)
MG = pd.DataFrame(OUT).set_index(["split", "packets", "method"])
print("\n=== F1 (b). AT THE SAME GAR — unknown FAR and look-alike (closest-1) FAR (%); lower = better; blank = GAR not reachable ===")
print(MG[[c for c in MG.columns if c.startswith("unknown")]].round(2).to_string()); print()
print(MG[[c for c in MG.columns if c.startswith("lookalike")]].round(1).to_string())
rng = np.random.default_rng(0); CI = []
for (sn, n_), w in W1.groupby(["split", "packets"], sort=False):
    recs = w.rec.unique(); base = w[w.method == "baseline (paper)"].groupby("rec")[["lookalike1", "unknown"]].agg(["sum", "count"])
    for mn in METHODS11:
        if mn == "baseline (paper)": continue
        oth = w[w.method == mn].groupby("rec")[["lookalike1", "unknown"]].agg(["sum", "count"]); idx = base.index.intersection(oth.index)
        for col in ["lookalike1", "unknown"]:
            bs, bc = base.loc[idx, (col, "sum")].values, base.loc[idx, (col, "count")].values; os_, oc_ = oth.loc[idx, (col, "sum")].values, oth.loc[idx, (col, "count")].values
            dif = [(os_[b].sum() / oc_[b].sum() - bs[b].sum() / bc[b].sum()) * 100 for b in rng.integers(0, len(idx), (2000, len(idx)))]
            CI.append(dict(split=sn, packets=n_, method=mn, metric=col, change_vs_baseline=(os_.sum() / oc_.sum() - bs.sum() / bc.sum()) * 100,
                           CI_low=np.percentile(dif, 2.5), CI_high=np.percentile(dif, 97.5), recordings=len(idx)))
CIT = pd.DataFrame(CI).set_index(["split", "packets", "method", "metric"])
print("\n=== F1 (c). CHANGE vs BASELINE at gate 99 % (percentage points, window-pooled) with paired RECORDING-bootstrap 95 % CI ===")
print(CIT.round(2).to_string())
print("-> an improvement is solid when the whole CI is below 0 (fewer attackers accepted) in BOTH splits.")
print("check: 'both together' rows in (a) must equal E10 (v2) gate 99 % rows (e.g. paper split 512: 87.29 / 0.33)")
F1.to_csv(os.path.join(WORK, "F1_identity_gate.csv")); W1.to_csv(os.path.join(WORK, "F1_windows.csv"))
