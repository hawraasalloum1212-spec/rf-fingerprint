"""Z2. FINAL FROZEN COMPARISON ON UNTOUCHED DATA (run ONCE; whatever it shows is what the paper reports)

Stage Z2 of the ORACLE authentication pipeline (stage 62 of 82 in run order).
Source: notebook cell(s) 91. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== Z2. FINAL FROZEN COMPARISON ON UNTOUCHED DATA (run ONCE; whatever it shows is what the paper reports) =====================
# Enrollment + validation: first 8 M samples (as in every experiment). TEST: samples 8 M – 20 M of the test recordings (never seen, Z1).
# Methods are FROZEN (no change after seeing this):
#   M0  "both together"                                   (E9/E10)
#   M1  M0 with the identity-specific gate               (F1, shrinkage 0.5)
#   M2  M0 + graph-neighbourhood verifier, K = 3 (primary) and K = 5   (G1)
#   M3  M0 + adaptive packets 256 -> 512                  (F3)
#   M2+M3  full pipeline                                  (H1)
#   CONTROL  M0 + the SAME verifier against K RANDOM registered radios, 20 different random draws (K = 3 and K = 5)
# PRE-REGISTERED graph test: the graph advantage is ESTABLISHED if graph K = 3 has lower look-alike FAR at the same GAR than at least
# 19 of the 20 random draws (p <= 0.05) in BOTH splits. K = 5 is reported as secondary. Leave-one-radio-out, 0.1 % val FAR, both splits.
assert all(v in globals() for v in ["M10", "M11", "Stage2", "Stage2N", "m_score", "s2_rows", "score_rows_", "FF_B", "INFO_B"]), \
    "run E10 (v2), F1, F3, G1, G1b, H1 and Z1 first"
import traceback, zlib
from contextlib import contextmanager
EMPTY = {f: np.zeros((0,) + FF[next(iter(KEYS))][f].shape[1:], np.float32) for f in FF[next(iter(KEYS))]}
@contextmanager
def untouched(dists):
    """temporarily replace the test recordings by their never-seen part (recordings that failed there are left out)"""
    ks = [k for k in KEYS if k[1] in dists]; saved = {k: (FF[k], INFO[k]) for k in ks}
    try:
        for k in ks:
            ok_ = FF_B.get(k) is not None and len(FF_B[k]["cf2"]) >= 16
            FF[k] = FF_B[k] if ok_ else EMPTY; INFO[k] = {**INFO[k], "snr_db": INFO_B[k]["snr_db"] if ok_ else np.nan}
        yield
    finally:
        for k, (f, i) in saved.items(): FF[k] = f; INFO[k] = i
class Stage2R(Stage2):
    """same stage-2 verifier, neighbours = K random registered radios (draw = seed)"""
    def __init__(self, m, ks, K, seed, U):
        self.m, self.W, self.Pv, self.nb = m, {}, {}, {}
        for c in m.cls:
            rng_ = np.random.default_rng(zlib.crc32(f"{seed}-{c}-{len(m.cls)}".encode())); nb = list(rng_.choice([o for o in m.cls if o != c], K, replace=False))
            grp = [c] + nb; X = np.concatenate([U[o] for o in grp]); y = np.concatenate([np.full(len(U[o]), o) for o in grp])
            W = LDA_(solver="eigen", shrinkage="auto").fit(X, y).scalings_[:, :len(grp) - 1]
            v = (U[c] - m.a[c]) @ W; self.W[c] = W; self.Pv[c] = np.linalg.pinv(LedoitWolf().fit(v).covariance_); self.nb[c] = nb
def enrol_U(m, ks):
    U = {c: [] for c in m.cls}
    for k in ks:
        g = feats(k, repS, m.n, max(1, m.n // 8)); s = SNR(k)
        if len(g) and np.isfinite(s): U[S2I[k[0]]].append(m.sc.transform(g) @ m.Pp - m.b * s)
    return {c: np.concatenate(v) for c, v in U.items()}
def win512(ds):
    Y, Q1, Q2, SN, R = [], [], [], [], []
    for k in keys(ds):
        q2 = feats(k, repS, 512); s = SNR(k)
        if not len(q2) or not np.isfinite(s): continue
        Y.append(np.full(len(q2), S2I[k[0]])); Q1.append(feats(k, repS, 256, 512)[:len(q2)]); Q2.append(q2); SN.append(np.full(len(q2), s)); R += [f"{k[0]}|{k[1]}|{k[2]}"] * len(q2)
    return np.concatenate(Y), np.concatenate(Q1), np.concatenate(Q2), np.concatenate(SN), np.array(R)
SPLITS = {"paper split": ([2, 14, 26, 50, 62], [38], [8, 20, 32, 44, 56]), "confirmation split": ([8, 26, 44, 62], [32], [14, 20, 38, 50, 56])}
QZ = [0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999, 0.9999]; NSEED = 20
a58, a79 = S2I["3123D58"], S2I["3123D79"]; TWIN_OF = {a58: a79, a79: a58}; RZ, WZ, ERRZ = [], [], []
def zrec(A, yt, kn, oc, nn1, hi):
    i = np.arange(len(yt)); Ah = A[~kn]; mk = (np.arange(len(SER))[None] != yt[kn][:, None]) & oc[None]
    return dict(known_GAR=A[i, yt][kn].mean() * 100, insider_FAR=A[kn][mk].mean() * 100, unknown_FAR=Ah[:, oc].mean() * 100,
                lookalike_closest1=Ah[:, nn1].mean() * 100, worst_target=Ah[:, oc].mean(0).max() * 100,
                twin=Ah[:, TWIN_OF[hi]].mean() * 100 if hi in TWIN_OF else np.nan)
def z_round(sname, gal, val, tst, h):
    hi = S2I[h]; oc = np.arange(len(SER)) != hi; enr = [k for k in keys(gal) if k[0] != h]
    ref = M10(enr, 512, False); Gh = [g for g in (feats(k, repS, 512, 64) for k in keys(gal) if k[0] == h) if len(g)]
    zh = ref.sc.transform(np.concatenate(Gh)).mean(0); dist = {c: float((zh - ref.a[c]) @ ref.P @ (zh - ref.a[c])) for c in ref.cls}; nn1 = min(dist, key=dist.get)
    m2, m1 = M10(enr, 512, True), M10(enr, 256, True); idg = M11(enr, 512, True, 0.5); U2 = enrol_U(m2, enr)
    G = {3: Stage2N(m2, enr, 3, "graph"), 5: Stage2N(m2, enr, 5, "graph")}; g1 = Stage2(m1, enr)
    RND = {(K, s): Stage2R(m2, enr, K, s, U2) for K in (3, 5) for s in range(NSEED)}
    yv, Q1v, Q2v, SNv, _ = win512(val); _, _, Iv, _ = idg.run(val); kv = yv != hi
    with untouched(tst):
        yt, Q1t, Q2t, SNt, Rt = win512(tst); _, _, It, _ = idg.run(tst)
    if len(Iv) != len(yv) or len(It) != len(yt): raise RuntimeError("window mismatch")
    yv, Q1v, Q2v, SNv, Iv = yv[kv], Q1v[kv], Q2v[kv], SNv[kv], Iv[kv]; kn = yt != hi; iv = np.arange(len(yv))
    if not (~kn).any() or not kn.any(): raise RuntimeError("no attacker or no genuine test windows")
    own = lambda D: D[iv, yv]
    Sv2, Dv2 = score_rows_(m2, Q2v, SNv); St2, Dt2 = score_rows_(m2, Q2t, SNt); Sv1, Dv1 = score_rows_(m1, Q1v, SNv); St1, Dt1 = score_rows_(m1, Q1t, SNt)
    def thr(S, y, far):
        mk = np.isfinite(S); mk[np.arange(len(y)), y] = False; mk[:, hi] = False; t = thr_for_far(S[mk], far); return np.nextafter(0, 1) if t <= 0 else t
    t2, t1, t1s = thr(Sv2, yv, 0.001), thr(Sv1, yv, 0.001), thr(Sv1, yv, 0.0001)
    GV = {K: (s2_rows(G[K], m2, Q2v, SNv), s2_rows(G[K], m2, Q2t, SNt)) for K in G}
    RV = {key: (s2_rows(s, m2, Q2v, SNv), s2_rows(s, m2, Q2t, SNt)) for key, s in RND.items()}
    out, win = [], []
    def add(name, A, q, extra=None):
        out.append(dict(split=sname, attacker=h, method=name, q=q, **zrec(A, yt, kn, oc, nn1, hi), **(extra or {})))
        if q == 0.99 and not name.startswith("random"):
            for r_, a1, au in zip(Rt[~kn], A[~kn][:, nn1], A[~kn][:, oc].mean(1)): win.append(dict(split=sname, method=name, rec=r_, lookalike1=float(a1), unknown=float(au)))
    for q in QZ:
        base = (St2 >= t2) & (Dt2 <= np.quantile(own(Dv2), q))
        add("M0 both together", base, q)
        add("M1 + identity gate", (St2 >= t2) & (It <= np.quantile(own(Iv), q)), q)
        for K in G: add(f"M2 + graph verifier K={K}", base & (GV[K][1] <= np.quantile(own(GV[K][0]), q)), q)
        for (K, s), (v_, t_) in RV.items(): add(f"random K={K} draw {s}", base & (t_ <= np.quantile(own(v_), q)), q)
    q99 = lambda D: np.quantile(own(D), 0.99); S1 = (St2 >= t2) & (Dt2 <= q99(Dv2)); S2g = GV[3][1] <= q99(GV[3][0])
    Gv1, Gt1 = s2_rows(g1, m1, Q1v, SNv), s2_rows(g1, m1, Q1t, SNt)
    ea = (St1 >= t1s) & (Dt1 <= np.quantile(own(Dv1), 0.90)); er = Dt1 > np.quantile(own(Dv1), 0.999); eag = ea & (Gt1 <= np.quantile(own(Gv1), 0.90))
    i = np.arange(len(yt))
    for name, A, U in [("M3 + adaptive packets", ea | (~ea & ~er & S1), np.where(ea | er, 256, 512)),
                       ("M2+M3 full pipeline (graph K=3 + adaptive)", eag | (~eag & ~er & S1 & S2g), np.where(eag | er, 256, 512))]:
        add(name, A, 0.99, dict(packets_genuine=U[i, yt][kn].mean(), packets_attacker=U[~kn][:, oc].mean()))
    return out, win
for sname, (gal, val, tst) in SPLITS.items():
    for h in tqdm(SER, desc=f"Z2 {sname[:5]}"):
        try: o, w = z_round(sname, gal, val, tst, h); RZ += o; WZ += w
        except Exception: ERRZ.append(f"{sname} | {h} | " + traceback.format_exc()[-700:])
Z = pd.DataFrame(RZ); W = pd.DataFrame(WZ); Z.to_csv(os.path.join(WORK, "Z2_final_untouched.csv"), index=False); W.to_csv(os.path.join(WORK, "Z2_final_windows.csv"), index=False)
print(f"Z2 finished: {len(RZ)} rows saved, {len(ERRZ)} rounds failed" + ("" if not ERRZ else "\nFIRST ERROR:\n" + ERRZ[0]))
Z["family"] = np.where(Z.method.str.startswith("random K=3"), "CONTROL random K=3 (20 draws)", np.where(Z.method.str.startswith("random K=5"), "CONTROL random K=5 (20 draws)", Z.method))
cols = ["known_GAR", "insider_FAR", "unknown_FAR", "lookalike_closest1", "twin"]
# ---- (a) operating point ----
op = Z[np.isclose(Z.q, 0.99)]
T_a = op.groupby(["split", "family"], sort=False)[cols + ["packets_genuine"]].mean()
T_a["worst_pair_FAR"] = op.groupby(["split", "family"], sort=False)["worst_target"].max()
print("\n=== Z2 (a). OPERATING POINT (q = 0.99), UNTOUCHED TEST DATA — averaged over 16 unknown attackers (%) ===")
print(T_a.round(2).to_string())
# ---- (b) same GAR + the pre-registered graph test ----
def curve_at(d, t, mt):
    c = d.groupby("q")[["known_GAR", mt]].mean().sort_values("known_GAR")
    return np.interp(t, c.known_GAR, c[mt]) if c.known_GAR.min() <= t <= c.known_GAR.max() else np.nan
rows, verdict = [], []
fixed = [m for m in Z.method.unique() if not m.startswith("random") and "adaptive" not in m and "pipeline" not in m]
for sn, d in Z.groupby("split", sort=False):
    for t in [78, 80, 82, 84, 86, 88]:
        for mt in ["unknown_FAR", "lookalike_closest1", "twin"]:
            row = dict(split=sn, GAR=t, metric=mt, **{m: curve_at(d[d.method == m], t, mt) for m in fixed})
            for K in (3, 5):
                rv = np.array([curve_at(d[d.method == f"random K={K} draw {s}"], t, mt) for s in range(NSEED)]); g = row[f"M2 + graph verifier K={K}"]
                row[f"random K={K} mean"] = np.nanmean(rv) if np.isfinite(rv).any() else np.nan
                row[f"graph K={K} beats random (of {NSEED})"] = int(np.sum(g < rv - 1e-9)) if np.isfinite(g) and np.isfinite(rv).all() else np.nan
            rows.append(row)
TB = pd.DataFrame(rows).set_index(["split", "metric", "GAR"]).sort_index(level=[0, 1], sort_remaining=False)
print("\n=== Z2 (b). AT THE SAME GAR (each method's single knob swept) — lower = better; blank = GAR not reachable ===")
print(TB.round(2).to_string())
# ---- (c) paired recording bootstrap vs M0 at the operating point ----
rng = np.random.default_rng(0); CI = []
for sn, w in W.groupby("split", sort=False):
    b = w[w.method == "M0 both together"].groupby("rec")[["lookalike1", "unknown"]].agg(["sum", "count"])
    for mn in [m for m in w.method.unique() if m != "M0 both together"]:
        o = w[w.method == mn].groupby("rec")[["lookalike1", "unknown"]].agg(["sum", "count"]); idx = b.index.intersection(o.index)
        for col in ["lookalike1", "unknown"]:
            bs, bc, os_, oc_ = b.loc[idx, (col, "sum")].values, b.loc[idx, (col, "count")].values, o.loc[idx, (col, "sum")].values, o.loc[idx, (col, "count")].values
            dif = [(os_[s].sum() / oc_[s].sum() - bs[s].sum() / bc[s].sum()) * 100 for s in rng.integers(0, len(idx), (2000, len(idx)))]
            CI.append(dict(split=sn, method=mn, metric=col, change_vs_M0=(os_.sum() / oc_.sum() - bs.sum() / bc.sum()) * 100,
                           CI_low=np.percentile(dif, 2.5), CI_high=np.percentile(dif, 97.5), recordings=len(idx)))
print("\n=== Z2 (c). CHANGE vs M0 at the operating point (percentage points) with paired recording-bootstrap 95 % CI ===")
print(pd.DataFrame(CI).set_index(["split", "method", "metric"]).round(2).to_string())
# ---- pre-registered verdict ----
print("\n=== PRE-REGISTERED GRAPH TEST (look-alike FAR at the same GAR; established if graph K=3 beats >= 19 of 20 random draws in BOTH splits) ===")
v = TB.xs("lookalike_closest1", level="metric")[[f"graph K=3 beats random (of {NSEED})", f"graph K=5 beats random (of {NSEED})"]]
print(v.to_string())
