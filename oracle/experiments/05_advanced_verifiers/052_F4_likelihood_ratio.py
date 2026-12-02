"""F4. CLAIMED-IDENTITY LIKELIHOOD RATIO:  Λ_A(x) = log p(x | A) − log p(x | background)

Stage F4 of the ORACLE authentication pipeline (stage 52 of 82 in run order).
Source: notebook cell(s) 68. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== F4. CLAIMED-IDENTITY LIKELIHOOD RATIO:  Λ_A(x) = log p(x | A) − log p(x | background) =====================
# p(x | A) = Gaussian around where radio A should be at this SNR ("both together" model: distance directions removed + shared drift).
# Four versions, fixed in advance:
#   LR-1  background = mixture of the OTHER registered radios, pooled covariance  (mathematically = the LDA posterior; sanity check)
#   LR-2  background = one Universal Background Model (UBM): a single Gaussian fitted to ALL enrolled windows; pooled covariance for A
#   LR-3  as LR-2, but p(x | A) uses A's OWN covariance (shrunk 50/50 toward pooled, as in F1)
#   LR-4  background = A's 3 most similar registered radios ("cohort"), every model with its own covariance
# Decision: accept the claim if Λ_A(x) ≥ θ, θ set on validation at 0.1 % FAR (registered impostors only), optionally + the 99 % gate.
# Compared with the baseline and "both together" at the operating point AND at the same GAR (θ swept). Leave-one-radio-out, both splits.
assert "M10" in globals(), "run E10 (v2) first"
from scipy.special import logsumexp
def gauss_ll(df, C):
    """log N(df; 0, C) for rows of df (shapes (n, d)); full constant kept so different covariances are comparable"""
    sgn, ld = np.linalg.slogdet(C); P = np.linalg.pinv(C)
    return -0.5 * (np.einsum("ni,ij,nj->n", df, P, df) + ld + df.shape[1] * np.log(2 * np.pi))
class LRModel:
    def __init__(self, ks, n, lam=0.5, cohort=3):
        self.m = M10(ks, n, True); m = self.m
        G = [(feats(k, repS, n, max(1, n // 8)), k) for k in ks]; G = [(g, k) for g, k in G if len(g) and np.isfinite(SNR(k))]
        res, allz = {c: [] for c in m.cls}, []
        for g, k in G:
            z = m.sc.transform(g) @ m.Pp; c = S2I[k[0]]; res[c].append(z - (m.a[c] + m.b * SNR(k))); allz.append(z)
        self.Cw = LedoitWolf().fit(np.concatenate([np.concatenate(v) for v in res.values()])).covariance_
        self.Cc = {c: (1 - lam) * LedoitWolf().fit(np.concatenate(v)).covariance_ + lam * self.Cw for c, v in res.items()}
        Z = np.concatenate(allz); self.mu_u = Z.mean(0); self.Cu = LedoitWolf().fit(Z).covariance_
        Pw = np.linalg.pinv(self.Cw)
        self.coh = {c: sorted([o for o in m.cls if o != c], key=lambda o: float((m.a[c] - m.a[o]) @ Pw @ (m.a[c] - m.a[o])))[:cohort] for c in m.cls}
    def run(self, ds):
        m = self.m; Y, OUT = [], {f"LR-{j}": [] for j in range(1, 5)}; D = []
        for k in keys(ds):
            Q = feats(k, repS, m.n); s = SNR(k)
            if not len(Q) or not np.isfinite(s): continue
            Z = m.sc.transform(Q) @ m.Pp; cls = m.cls
            llw = {c: gauss_ll(Z - (m.a[c] + m.b * s), self.Cw) for c in cls}; llc = {c: gauss_ll(Z - (m.a[c] + m.b * s), self.Cc[c]) for c in cls}
            llu = gauss_ll(Z - self.mu_u, self.Cu)
            L = {f"LR-{j}": np.full((len(Q), len(SER)), -np.inf) for j in range(1, 5)}
            for c in cls:
                oth = [o for o in cls if o != c]
                L["LR-1"][:, c] = llw[c] - (logsumexp(np.stack([llw[o] for o in oth]), axis=0) - np.log(len(oth)))
                L["LR-2"][:, c] = llw[c] - llu
                L["LR-3"][:, c] = llc[c] - llu
                L["LR-4"][:, c] = llc[c] - (logsumexp(np.stack([llc[o] for o in self.coh[c]]), axis=0) - np.log(len(self.coh[c])))
            df = Z[:, None] - np.stack([m.a[c] + m.b * s for c in cls])[None]; dd = np.full((len(Q), len(SER)), np.inf)
            dd[:, cls] = np.einsum("nci,ij,ncj->nc", df, m.P, df)
            for j in L: OUT[j].append(L[j])
            D.append(dd); Y.append(np.full(len(Q), S2I[k[0]]))
        return np.concatenate(Y), {j: np.concatenate(v) for j, v in OUT.items()}, np.concatenate(D)
SPLITS = {"paper split": ([2, 14, 26, 50, 62], [38], [8, 20, 32, 44, 56]), "confirmation split": ([8, 26, 44, 62], [32], [14, 20, 38, 50, 56])}
a58, a79 = S2I["3123D58"], S2I["3123D79"]; TWIN_OF = {a58: a79, a79: a58}; R4_ = []
def thr_val(yv, Sv, hi, far):
    iv = np.arange(len(yv)); mk = np.isfinite(Sv); mk[iv, yv] = False; mk[:, hi] = False; return thr_for_far(Sv[mk], far)
def rec(A, yt, kn, oc, nn1, hi, **kw):
    i = np.arange(len(yt)); Ah = A[~kn]; mk = (np.arange(len(SER))[None] != yt[kn][:, None]) & oc[None]
    return dict(known_GAR=A[i, yt][kn].mean() * 100, insider_FAR=A[kn][mk].mean() * 100, unknown_FAR=Ah[:, oc].mean() * 100,
                lookalike_closest1=Ah[:, nn1].mean() * 100, twin=Ah[:, TWIN_OF[hi]].mean() * 100 if hi in TWIN_OF else np.nan, **kw)
for sname, (gal, val, tst) in SPLITS.items():
    for n_ in [256, 512]:
        for h in tqdm(SER, desc=f"F4 {sname[:5]} | {n_}", leave=False):
            hi = S2I[h]; oc = np.arange(len(SER)) != hi; enr = [k for k in keys(gal) if k[0] != h]
            try:
                ref = M10(enr, n_, False); Gh = [g for g in (feats(k, repS, n_, max(1, n_ // 8)) for k in keys(gal) if k[0] == h) if len(g)]
                zh = ref.sc.transform(np.concatenate(Gh)).mean(0); lr = LRModel(enr, n_)
                yv, Lv, Dv = lr.run(val); yt, Lt, Dt = lr.run(tst); ybv, Sbv, _ = ref.run(val); ybt, Sbt, Dbt = ref.run(tst)
            except ValueError: continue
            dist = {c: float((zh - ref.a[c]) @ ref.P @ (zh - ref.a[c])) for c in ref.cls}; nn1 = min(dist, key=dist.get)       # labelling only
            kv = yv != hi; kn = yt != hi
            if not (~kn).any() or not kn.any(): continue
            r99 = np.quantile(Dv[kv][np.arange(kv.sum()), yv[kv]], 0.99); gate = Dt <= r99
            kb = ybv != hi; tb = thr_val(ybv[kb], Sbv[kb], hi, 0.001); tb = np.nextafter(0, 1) if tb <= 0 else tb
            rb = np.quantile(ref.run(val)[2][kb][np.arange(kb.sum()), ybv[kb]], 0.99)
            R4_.append(dict(split=sname, packets=n_, attacker=h, method="baseline (paper) + gate", **rec((Sbt >= tb) & (Dbt <= rb), ybt, ybt != hi, oc, nn1, hi)))
            for j in ["LR-1", "LR-2", "LR-3", "LR-4"]:
                th = thr_val(yv[kv], Lv[j][kv], hi, 0.001)
                for gname, A in [("", Lt[j] >= th), (" + gate", (Lt[j] >= th) & gate)]:
                    R4_.append(dict(split=sname, packets=n_, attacker=h, method=j + gname, **rec(A, yt, kn, oc, nn1, hi)))
                for qi, qq in enumerate([0.001, 0.003, 0.01, 0.03, 0.1, 0.2, 0.3]):                                   # θ sweep for same-GAR curves
                    th_q = np.quantile(Lv[j][kv][np.arange(kv.sum()), yv[kv]], qq)
                    R4_.append(dict(split=sname, packets=n_, attacker=h, method=j + " (sweep)", step=qi, **rec((Lt[j] >= th_q) & gate, yt, kn, oc, nn1, hi)))
            for qi, qq in enumerate([0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999]):                                      # "both together" gate sweep
                R4_.append(dict(split=sname, packets=n_, attacker=h, method="LR-1 (gate sweep)", step=qi,
                                **rec((Lt["LR-1"] >= thr_val(yv[kv], Lv["LR-1"][kv], hi, 0.001)) & (Dt <= np.quantile(Dv[kv][np.arange(kv.sum()), yv[kv]], qq)), yt, kn, oc, nn1, hi)))
F4 = pd.DataFrame(R4_); cols = ["known_GAR", "insider_FAR", "unknown_FAR", "lookalike_closest1", "twin"]
print("=== F4 (a). OPERATING POINTS — θ at 0.1 % val FAR (registered impostors), averaged over 16 unknown attackers (%) ===")
print(F4[~F4.method.str.contains("sweep")].groupby(["split", "packets", "method"], sort=False)[cols].mean().round(2).to_string())
rows = []
for (sn, n_), d in F4[F4.method.str.contains("sweep")].groupby(["split", "packets"], sort=False):
    for mn, c in d.groupby("method", sort=False):
        c = c.groupby("step")[["known_GAR", "unknown_FAR", "lookalike_closest1"]].mean().sort_values("known_GAR"); row = dict(split=sn, packets=n_, method=mn.replace(" (sweep)", " + gate (θ swept)"))
        for t in [80, 82, 84, 86, 88]:
            ok = c.known_GAR.min() <= t <= c.known_GAR.max()
            row[f"unknown@{t}"] = np.interp(t, c.known_GAR, c.unknown_FAR) if ok else np.nan
            row[f"lookalike1@{t}"] = np.interp(t, c.known_GAR, c.lookalike_closest1) if ok else np.nan
        rows.append(row)
MG4 = pd.DataFrame(rows).set_index(["split", "packets", "method"])
print("\n=== F4 (b). AT THE SAME GAR (all with the 99 % gate) — lower = better; 'LR-1 (gate sweep)' is the 'both together' reference ===")
print(MG4.round(2).to_string())
print("check: 'LR-1 + gate' should be close to E10 (v2) 'both together | gate 99 %' (LR-1 is the LDA posterior written as a likelihood ratio)")
F4.to_csv(os.path.join(WORK, "F4_likelihood_ratio.csv"))
