"""F5. SEQUENTIAL PROBABILITY RATIO TEST (SPRT) WITH A PACKET-CORRELATION MODEL

Stage F5 of the ORACLE authentication pipeline (stage 53 of 82 in run order).
Source: notebook cell(s) 69. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== F5. SEQUENTIAL PROBABILITY RATIO TEST (SPRT) WITH A PACKET-CORRELATION MODEL =====================
# The receiver reads the signal in blocks of B = 64 packets (f_1, f_2, ...) and accumulates evidence for the claimed radio A:
#     S_n = log p(f_1..f_n | A) − log p(f_1..f_n | background)          background = the other registered radios (equal-weight mixture)
#   (1) INDEPENDENT model : p(f_1..f_n | A) = Π_j N(f_j ; μ_A(SNR), Σ)                      -> what the textbook formula assumes
#   (2) AR(1) model       : f_j − μ_A = ρ ∘ (f_{j−1} − μ_A) + e_j ,  e_j ~ N(0, Σ_e)         -> consecutive blocks are correlated
#       ρ (one value per trait) and Σ_e are estimated from the ENROLLMENT recordings only (lag-1 correlation of block residuals).
# Wald's rule: accept when S_n ≥ a (and the signal is inside the 99 % gate at that point), reject when S_n ≤ −b, else read the next block;
# after 8 blocks (512 packets) with no decision -> not accepted by the fingerprint (step-up).
#   Wald thresholds  : a = log((1−β)/α), b = log((1−α)/β) with α = 0.1 % (target FAR), β = 1 %  -> tests whether the formula is CALIBRATED
#   Calibrated       : b as Wald, a = smallest value whose validation registered-impostor FAR ≤ 0.1 %
# Model = "both together" (distance directions removed + shared drift). Same 512-packet windows as the fixed-512 reference. Both splits.
assert "M10" in globals(), "run E10 (v2) first"
from scipy.special import logsumexp
B, NB, ALPHA, BETA = 64, 8, 0.001, 0.01
A_WALD, B_WALD = np.log((1 - BETA) / ALPHA), np.log((1 - ALPHA) / BETA)
def block_windows(m, ds):
    """512-packet windows split into 8 consecutive 64-packet blocks, in the model's feature space; returns labels, blocks (N,8,d), SNR"""
    Y, Zs, SN = [], [], []
    for k in keys(ds):
        q = feats(k, repS, B); s = SNR(k); nw = len(q) // NB
        if nw == 0 or not np.isfinite(s): continue
        z = (m.sc.transform(q[:nw * NB]) @ m.Pp).reshape(nw, NB, -1); Y.append(np.full(nw, S2I[k[0]])); Zs.append(z); SN.append(np.full(nw, s))
    return np.concatenate(Y), np.concatenate(Zs), np.concatenate(SN)
class SPRT:
    def __init__(self, ks):
        self.m = m = M10(ks, B, True); R = []
        for k in ks:
            q = feats(k, repS, B); s = SNR(k)
            if len(q) < 2 or not np.isfinite(s): continue
            R.append(m.sc.transform(q) @ m.Pp - (m.a[S2I[k[0]]] + m.b * s))
        num = sum((r[1:] * r[:-1]).sum(0) for r in R); den = sum((r[:-1] ** 2).sum(0) for r in R)
        self.rho = np.clip(np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0), 0, 0.95)
        allr = np.concatenate(R); self.P0 = np.linalg.pinv(LedoitWolf().fit(allr).covariance_)
        self.Pe = np.linalg.pinv(LedoitWolf().fit(np.concatenate([r[1:] - self.rho * r[:-1] for r in R])).covariance_)
    def scores(self, Zw, SNw, ar):
        """cumulative log-likelihood ratio (N, 8, 16) and cumulative-mean gate distance (N, 8, 16)"""
        m = self.m; cls = m.cls; mu = np.stack([m.a[c] + m.b * SNw[:, None] for c in cls], 1)              # (N, K, d)
        r = Zw[:, :, None, :] - mu[:, None]                                                                 # (N, 8, K, d)
        if ar:
            e = r.copy(); e[:, 1:] = r[:, 1:] - self.rho * r[:, :-1]
            q = np.einsum("njki,il,njkl->njk", e, self.Pe, e); q[:, 0] = np.einsum("nki,il,nkl->nk", r[:, 0], self.P0, r[:, 0])
        else:
            q = np.einsum("njki,il,njkl->njk", r, self.P0, r)
        ll = np.cumsum(-0.5 * q, 1); L = np.full(ll.shape[:2] + (len(SER),), -np.inf)
        for j, c in enumerate(cls):
            oth = [o for o in range(len(cls)) if o != j]
            L[:, :, c] = ll[:, :, j] - (logsumexp(ll[:, :, oth], axis=2) - np.log(len(oth)))
        zbar = np.cumsum(Zw, 1) / np.arange(1, NB + 1)[None, :, None]; df = zbar[:, :, None, :] - mu[:, None]
        D = np.full(L.shape, np.inf); D[:, :, cls] = np.einsum("njki,il,njkl->njk", df, m.P, df); return L, D
def decide(L, D, rj, a, b):
    """first block where accept / reject fires; returns accepted (N,16) and packets used (N,16)"""
    acc = (L >= a) & (D <= rj[None, :, None]); rej = L <= -b; big = NB + 5
    fa = np.where(acc.any(1), acc.argmax(1), big); fr = np.where(rej.any(1), rej.argmax(1), big)
    return fa < fr, np.where(np.minimum(fa, fr) < big, (np.minimum(fa, fr) + 1) * B, NB * B)
def far_val(Av, yv, hi):
    iv = np.arange(len(yv)); mk = np.ones_like(Av, bool); mk[iv, yv] = False; mk[:, hi] = False; return Av[mk].mean()
SPLITS = {"paper split": ([2, 14, 26, 50, 62], [38], [8, 20, 32, 44, 56]), "confirmation split": ([8, 26, 44, 62], [32], [14, 20, 38, 50, 56])}
a58, a79 = S2I["3123D58"], S2I["3123D79"]; TWIN_OF = {a58: a79, a79: a58}; R5_, RHO = [], []
GRID = np.r_[np.linspace(0, 20, 81), np.linspace(20.5, 300, 160)]
for sname, (gal, val, tst) in SPLITS.items():
    for h in tqdm(SER, desc=f"F5 {sname[:5]}", leave=False):
        hi = S2I[h]; oc = np.arange(len(SER)) != hi; enr = [k for k in keys(gal) if k[0] != h]
        try:
            ref = M10(enr, 512, False); Gh = [g for g in (feats(k, repS, 512, 64) for k in keys(gal) if k[0] == h) if len(g)]
            zh = ref.sc.transform(np.concatenate(Gh)).mean(0); sp = SPRT(enr); m512 = M10(enr, 512, True)
            yv, Zv, SNv = block_windows(sp.m, val); yt, Zt, SNt = block_windows(sp.m, tst)
            yv5, Sv5, Dv5 = m512.run(val); yt5, St5, Dt5 = m512.run(tst)
        except ValueError: continue
        dist = {c: float((zh - ref.a[c]) @ ref.P @ (zh - ref.a[c])) for c in ref.cls}; nn1 = min(dist, key=dist.get)          # labelling only
        RHO.append(sp.rho); kv = yv != hi; kn = yt != hi; i = np.arange(len(yt))
        if not (~kn).any() or not kn.any() or not kv.any(): continue
        def row(name, A, U, extra=None):
            Ah = A[~kn]; mk = (np.arange(len(SER))[None] != yt[kn][:, None]) & oc[None]
            R5_.append(dict(split=sname, system=name, attacker=h, known_GAR=A[i, yt][kn].mean() * 100, insider_FAR=A[kn][mk].mean() * 100,
                            unknown_FAR=Ah[:, oc].mean() * 100, lookalike_closest1=Ah[:, nn1].mean() * 100,
                            twin=Ah[:, TWIN_OF[hi]].mean() * 100 if hi in TWIN_OF else np.nan,
                            packets_genuine=U[i, yt][kn].mean(), packets_attacker=U[~kn][:, oc].mean(), **(extra or {})))
        k5 = yv5 != hi; Sk, yk = Sv5[k5], yv5[k5]; mk5 = np.ones_like(Sk, bool); mk5[np.arange(len(yk)), yk] = False; mk5[:, hi] = False
        t5 = thr_for_far(Sk[mk5], 0.001)
        t5 = np.nextafter(0, 1) if t5 <= 0 else t5; r5 = np.quantile(Dv5[k5][np.arange(k5.sum()), yv5[k5]], 0.99)
        if len(yt5) == len(yt) and (yt5 == yt).all():
            row("fixed 512 (both together)", (St5 >= t5) & (Dt5 <= r5), np.full(St5.shape, 512.0))
        for ar, nm in [(False, "independent"), (True, "AR(1) correlation")]:
            Lv, Dv = sp.scores(Zv[kv], SNv[kv], ar); Lt, Dt = sp.scores(Zt, SNt, ar)
            rj = np.array([np.quantile(Dv[np.arange(kv.sum()), j, yv[kv]], 0.99) for j in range(NB)])
            Av, _ = decide(Lv, Dv, rj, A_WALD, B_WALD); At, Ut = decide(Lt, Dt, rj, A_WALD, B_WALD)
            row(f"SPRT {nm}, Wald thresholds", At, Ut, dict(val_insider_FAR_with_Wald=far_val(Av, yv[kv], hi) * 100))
            fv = np.array([far_val(decide(Lv, Dv, rj, a_, B_WALD)[0], yv[kv], hi) for a_ in GRID]); ok = np.where(fv <= ALPHA)[0]
            a_cal = GRID[ok[0]] if len(ok) else GRID[-1]; At, Ut = decide(Lt, Dt, rj, a_cal, B_WALD)
            row(f"SPRT {nm}, calibrated a", At, Ut, dict(a_threshold=a_cal))
F5 = pd.DataFrame(R5_)
print(f"=== F5. SPRT — blocks of {B} packets, max {B * NB}; target FAR α = {ALPHA*100:g} %, Wald a = {A_WALD:.2f}, b = {B_WALD:.2f}; averaged over 16 unknown attackers (%) ===")
print(F5.groupby(["split", "system"], sort=False).mean(numeric_only=True).round(2).to_string())
NM = names_of(repS) if "names_of" in globals() else (CF2_NAMES if "CF2_NAMES" in globals() else [f"trait{j}" for j in range(len(RHO[0]))])
print("\nestimated lag-1 correlation ρ between consecutive 64-packet blocks, per trait after the distance projection (mean over rounds; 0 = independent):")
print(pd.Series(np.mean(RHO, 0), index=NM[:len(RHO[0])]).round(2).to_string())
print("\n-> 'val_insider_FAR_with_Wald' vs the 0.1 % target shows whether the textbook (independent) formula is calibrated; the AR(1) model should be closer.")
print("-> SPRT is useful if its FARs are close to 'fixed 512' while packets_genuine / packets_attacker are clearly below 512.")
F5.to_csv(os.path.join(WORK, "F5_sprt.csv"))
