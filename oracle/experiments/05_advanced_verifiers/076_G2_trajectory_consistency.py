"""G2. TRAJECTORY-CONSISTENT AUTHENTICATION: is the evidence STABLE as packets arrive?

Stage G2 of the ORACLE authentication pipeline (stage 76 of 82 in run order).
Source: notebook cell(s) 107. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== G2. TRAJECTORY-CONSISTENT AUTHENTICATION: is the evidence STABLE as packets arrive? =====================
# Inspired by "trajectory evaluation". Each 512-packet decision window is read in 8 blocks of 64 packets; after every block the system
# scores the CUMULATIVE signal so far (64, 128, ..., 512 packets) -> a trajectory of evidence for the claimed radio.
# Final decision = the current system ("both together" at 512 packets + 99 % gate) PLUS one trajectory rule (fixed in advance):
#   T-a  the claimed radio was the best match at ALL 8 points of the trajectory
#   T-b  the claimed radio was the best match at the last 4 points (256..512 packets)
#   T-c  the claimed radio's score did not fluctuate more than 99 % of genuine validation trajectories (std of its log-score)
# Compared with simply tightening the current gate to reach the SAME GAR. Leave-one-radio-out, both splits.
assert "M10" in globals(), "run E10 (v2) first"
from scipy.special import logsumexp
def trajectories(m64, ds):
    """log-probabilities of every identity after 1..8 blocks of 64 packets (N, 8, 16), one row per 512-packet window"""
    out = []
    for k in keys(ds):
        q = feats(k, repS, 64); s = SNR(k); nw = len(q) // 8
        if nw == 0 or not np.isfinite(s): continue
        z = (m64.sc.transform(q[:nw * 8]) @ m64.Pp).reshape(nw, 8, -1); zc = np.cumsum(z, 1) / np.arange(1, 9)[None, :, None]
        M = np.stack([m64.a[c] + m64.b * s for c in m64.cls]); df = zc[:, :, None, :] - M[None, None]
        L = -0.5 * np.einsum("njki,il,njkl->njk", df, m64.P, df); L = L - logsumexp(L, axis=2, keepdims=True)
        T = np.full((nw, 8, len(SER)), -np.inf); T[:, :, m64.cls] = L; out.append(T)
    return np.concatenate(out)
SPLITS = {"paper split": ([2, 14, 26, 50, 62], [38], [8, 20, 32, 44, 56]), "confirmation split": ([8, 26, 44, 62], [32], [14, 20, 38, 50, 56])}
a58, a79 = S2I["3123D58"], S2I["3123D79"]; TWIN_OF = {a58: a79, a79: a58}; RT = []
def rect(A, yt, kn, oc, nn1, hi):
    i = np.arange(len(yt)); Ah = A[~kn]; mk = (np.arange(len(SER))[None] != yt[kn][:, None]) & oc[None]
    return dict(known_GAR=A[i, yt][kn].mean() * 100, insider_FAR=A[kn][mk].mean() * 100, unknown_FAR=Ah[:, oc].mean() * 100,
                lookalike_closest1=Ah[:, nn1].mean() * 100, twin=Ah[:, TWIN_OF[hi]].mean() * 100 if hi in TWIN_OF else np.nan)
for sname, (gal, val, tst) in SPLITS.items():
    for h in tqdm(SER, desc=f"G2 {sname[:5]}", leave=False):
        hi = S2I[h]; oc = np.arange(len(SER)) != hi; enr = [k for k in keys(gal) if k[0] != h]
        try:
            ref = M10(enr, 512, False); Gh = [g for g in (feats(k, repS, 512, 64) for k in keys(gal) if k[0] == h) if len(g)]
            zh = ref.sc.transform(np.concatenate(Gh)).mean(0); m = M10(enr, 512, True); m64 = M10(enr, 64, True)
            yv, Sv, Dv = m.run(val); yt, St, Dt = m.run(tst); Tv, Tt = trajectories(m64, val), trajectories(m64, tst)
        except ValueError: continue
        if len(Tt) != len(yt) or len(Tv) != len(yv): continue
        dist = {c: float((zh - ref.a[c]) @ ref.P @ (zh - ref.a[c])) for c in ref.cls}; nn1 = min(dist, key=dist.get)           # labelling only
        kv = yv != hi; kn = yt != hi
        if not (~kn).any() or not kn.any(): continue
        yv_, Sv_, Dv_, Tv_ = yv[kv], Sv[kv], Dv[kv], Tv[kv]; iv = np.arange(len(yv_))
        mkv = np.ones_like(Sv_, bool); mkv[iv, yv_] = False; mkv[:, hi] = False; tau = thr_for_far(Sv_[mkv], 0.001)
        tau = np.nextafter(0, 1) if tau <= 0 else tau; own = Dv_[iv, yv_]
        top = (Tt == Tt.max(2, keepdims=True)) & np.isfinite(Tt)                                                       # (N, 8, 16): claim is best match
        sd_t = np.where(np.isfinite(Tt).all(1), np.nan_to_num(Tt, neginf=-50).std(1), np.inf)
        sd_v = np.nan_to_num(Tv_[iv, :, yv_], neginf=-50).std(1); lim = np.quantile(sd_v, 0.99)
        base = (St >= tau) & (Dt <= np.quantile(own, 0.99))
        for q in [0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999]:
            RT.append(dict(split=sname, attacker=h, system="current system, gate swept", q=q, **rect((St >= tau) & (Dt <= np.quantile(own, q)), yt, kn, oc, nn1, hi)))
        for nm, A in [("+ T-a: best match at all 8 points", base & top.all(1)), ("+ T-b: best match at last 4 points", base & top[:, 4:].all(1)),
                      ("+ T-c: stable score (99 % of genuine)", base & (sd_t <= lim))]:
            RT.append(dict(split=sname, attacker=h, system=nm, q=np.nan, **rect(A, yt, kn, oc, nn1, hi)))
G2 = pd.DataFrame(RT); rows = []
for sn, d in G2.groupby("split", sort=False):
    cur = d[d.system == "current system, gate swept"].groupby("q")[["known_GAR", "unknown_FAR", "lookalike_closest1", "twin"]].mean().sort_values("known_GAR")
    rows.append(dict(split=sn, system="current system (gate 99 %)", **cur.loc[0.99].to_dict()))
    for sy, p in d[d.system != "current system, gate swept"].groupby("system", sort=False):
        mm = p[["known_GAR", "insider_FAR", "unknown_FAR", "lookalike_closest1", "twin"]].mean(); g = mm.known_GAR; ok = cur.known_GAR.min() <= g <= cur.known_GAR.max()
        rows.append(dict(split=sn, system=sy, **mm.to_dict(), **{f"current_{mt}_same_GAR": (np.interp(g, cur.known_GAR, cur[mt]) if ok else np.nan)
                                                                  for mt in ["unknown_FAR", "lookalike_closest1", "twin"]}))
print("=== G2. TRAJECTORY RULES vs SIMPLY TIGHTENING THE GATE TO THE SAME GAR — 512 packets, averaged over 16 unknown attackers (%) ===")
print(pd.DataFrame(rows).set_index(["split", "system"]).round(2).to_string())
print("-> a trajectory rule helps if its unknown_FAR / lookalike_closest1 / twin are LOWER than the 'current_..._same_GAR' columns of its row.")
G2.to_csv(os.path.join(WORK, "G2_trajectory.csv"))
