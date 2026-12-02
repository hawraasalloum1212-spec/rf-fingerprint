"""C1. CHANNEL-CONDITIONED ENROLLMENT: "make device A at 8 ft look like it is at the probe's distance"

Stage C1 of the ORACLE authentication pipeline (stage 18 of 82 in run order).
Source: notebook cell(s) 28. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== C1. CHANNEL-CONDITIONED ENROLLMENT: "make device A at 8 ft look like it is at the probe's distance" =====================
# Your idea: all 16 radios are enrolled at ONE distance (8 ft). When a device at another distance claims "I am A", the receiver
# measures the probe's SNR (it can do this itself, no trust in a claimed distance), degrades every enrolled 8 ft recording to
# that SNR (white noise, or multipath channel + noise), passes it through the SAME receiver, and compares the probe with these
# channel-conditioned references. Run after P0 (uses ev, thr_for_far, gen_imp, global_at_gar, pair_counts, arr, grp_arr).
#   M0 natural 8 ft references                | M1  references degraded to the probe's SNR (noise)
#   M1c references degraded with multipath + noise to the probe's SNR
#   M2 = M0 + best match | M3 = M1 + best match | M3c = M1c + best match   (best match: claimed radio must also be the top score)
# Same LDA, same claimed-identity rule; thresholds from 38 ft only (1 % / 0.1 % FAR and M0's validation GAR = the same-GAR check).
# Test: every distance that is neither enrollment (8 ft) nor validation (38 ft); 62 ft reported separately.
# Feasibility check first (the reviewer's step 8): do the conditioned references move toward the REAL distant recordings of the
# SAME radio, and do they stay away from the other radios?  ~30-40 min the first time (augmentation cached on Drive).
import zlib
assert "ev" in globals(), "run P0 first"
ENR_D, VAL_D = [8], [38]; TEST_D = [int(d) for d in DIST if d not in ENR_D + VAL_D]; UNSEEN = [d for d in TEST_D if d != 62]
N_AUG = min(N_READ, 2_500_000); LEVELS = [30, 27, 24, 21, 18, 15, 12, 9, 6]; VARIANTS = ["noise", "noise+multipath"]
rep, _, _ = cfg("S3"); fs_, sl_ = REPS[rep]; F_AUG = N_AUG // P0; n = int(min(128, max(8, F_AUG // 2)))
def receiver_c(x):
    t1, q = detect_frames(x); t1 = t1[(q > 0.5) & (t1 >= 192)]
    if len(t1) < 0.6 * (len(x) // P0):
        t2, q2 = robust_frames(x); t2 = t2[q2 > 0.2]
        if len(t2) > len(t1): t1 = t2
    if len(t1) < 2: return None, np.nan
    sp = int(np.median(np.diff(t1))); K = int(max(8, min(K_MAX, (sp - 320) // 80 - 1))); t1 = t1[t1 + 128 + 80 * max(K, K1) + 80 < len(x)]
    cf2, mod, evm, snr = frame_features_v2(x, t1, K)
    if snr < 10: cf2, mod, evm, snr = frame_features_v2(x, t1, K, w_avg=8)
    return cf2, snr
def degrade_c(x, s_now, s_tgt, rng):
    p = np.mean(np.abs(x) ** 2); ps = p / (1 + 10 ** (-s_now / 10)); add = max(ps * (10 ** (-s_tgt / 10) - 10 ** (-s_now / 10)), 0)
    return (x + np.sqrt(add / 2) * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))).astype(np.complex64)
def multipath_c(x, rng):
    trms = rng.uniform(0.5, 2.0); p = np.exp(-np.arange(8) / trms); p /= p.sum()
    h = np.sqrt(p / 2) * (rng.standard_normal(8) + 1j * rng.standard_normal(8)); h /= np.sqrt(np.sum(np.abs(h) ** 2))
    return np.convolve(x, h)[:len(x)].astype(np.complex64)
c1_cache = os.path.join(WORK, f"C1_conditioned_{'_'.join(map(str, ENR_D))}ft_{N_AUG}.npz")
AUGC = np.load(c1_cache, allow_pickle=True)["AUGC"].item() if os.path.exists(c1_cache) else {}
paths = {(r.serial, r.dist, r.run): r.path for r in man.itertuples()}
todo_k = [k for k in keys(ENR_D) if any((k, L, v) not in AUGC for L in LEVELS for v in VARIANTS)]
for i, k in enumerate(tqdm(todo_k, desc="conditioning the 8 ft enrollment recordings")):
    x = np.asarray(np.memmap(paths[k], dtype=np.complex128, mode="r")[:N_AUG]).astype(np.complex64); s0 = float(INFO[k]["snr_db"])
    for L in LEVELS:
        for v in VARIANTS:
            if (k, L, v) in AUGC: continue
            if L >= s0 - 0.5: AUGC[(k, L, v)] = None; continue                # noise cannot RAISE the SNR: natural features are used
            rng = np.random.default_rng(zlib.crc32(str((k, L, v)).encode())); xx = multipath_c(x, rng) if v == "noise+multipath" else x
            cf2, snr = receiver_c(degrade_c(xx, s0, L, rng)); AUGC[(k, L, v)] = None if cf2 is None else dict(cf2=cf2, snr=snr)
    np.savez(c1_cache, AUGC=np.array(AUGC, dtype=object))
nat_c = lambda k: arr(k, rep)[:F_AUG]                                          # natural 8 ft features from the SAME stretch of signal
aug_c = lambda k, L, v: (nat_c(k) if AUGC.get((k, L, v)) is None else (AUGC[(k, L, v)]["cf2"] if sl_ is None else AUGC[(k, L, v)]["cf2"][:, sl_]).astype(np.float64))
ENR_SNR = float(np.median([INFO[k]["snr_db"] for k in keys(ENR_D)]))
LEV_SNR = {v: {L: float(np.nanmedian([AUGC[(k, L, v)]["snr"] for k in keys(ENR_D) if AUGC.get((k, L, v)) is not None] or [np.nan])) for L in LEVELS} for v in VARIANTS}
print(f"enrollment {ENR_D} ft: median SNR {ENR_SNR:.1f} dB | {n} packets per decision | reference sets (target -> measured median SNR):")
print(pd.DataFrame(LEV_SNR).round(1).to_string())
_C1M = {}
def ref_model(v, L):
    """LDA on the 16 radios' enrollment recordings, natural (v=None) or conditioned to level L"""
    if (v, L) not in _C1M:
        ks = keys(ENR_D); G = [grp_arr(nat_c(k) if v is None else aug_c(k, L, v), n, max(1, n // 8)) for k in ks]
        X = np.concatenate(G); y = np.concatenate([np.full(len(g), S2I[k[0]]) for g, k in zip(G, ks)])
        sc = StandardScaler().fit(X); m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(sc.transform(X), y)
        def f(Q, m=m, sc=sc): out = np.zeros((len(Q), len(SER))); out[:, m.classes_] = m.predict_proba(sc.transform(Q)); return out
        _C1M[(v, L)] = (f, sc, np.stack([sc.transform(X)[y == c].mean(0) for c in range(len(SER))]))
    return _C1M[(v, L)]
def level_for(v, snr):
    """reference set matched to the probe's MEASURED SNR (natural if the probe is as clean as the enrollment)"""
    if v is None or not np.isfinite(snr) or snr >= ENR_SNR - 1.5: return None
    lv = {L: s for L, s in LEV_SNR[v].items() if np.isfinite(s)}
    return min(lv, key=lambda L: abs(lv[L] - snr)) if lv else None
def scores_c(v, ds):
    Y, S, R, LV = [], [], [], []
    for k in keys(ds):
        Q = grp_arr(arr(k, rep), n)
        if not len(Q): continue
        L = level_for(v, float(INFO[k]["snr_db"])); f = ref_model(None if L is None else v, L)[0]
        S.append(f(Q)); Y.append(np.full(len(Q), S2I[k[0]])); R += [f"{k[0]}|{k[1]}|{k[2]}"] * len(Q); LV += [L] * len(Q)
    return np.concatenate(Y), np.concatenate(S), np.array(R), np.array(LV, dtype=object)

# ---------------- FEASIBILITY (descriptive): does conditioning move each radio's reference toward ITS real distant recordings? ----------------
FE = []
for d in TEST_D:
    for v in [None] + VARIANTS:
        own, oth, top = [], [], []
        for k in keys([d]):
            L = level_for(v, float(INFO[k]["snr_db"])); _, sc, C = ref_model(None if L is None else v, L)
            z = sc.transform(arr(k, rep).mean(0, keepdims=True))[0]; dd = np.linalg.norm(C - z, axis=1); t = S2I[k[0]]
            own.append(dd[t]); oth.append(np.min(np.delete(dd, t))); top.append(dd.argmin() == t)
        FE.append(dict(distance=f"{d} ft", references="natural 8 ft" if v is None else f"conditioned ({v})", dist_to_OWN=np.median(own),
                       dist_to_NEAREST_OTHER=np.median(oth), own_is_nearest=np.mean(top) * 100, recordings=len(own)))
FE = pd.DataFrame(FE).set_index(["distance", "references"])
print("\n=== C1 FEASIBILITY — real recording at each distance vs every radio's reference (standardized units, median over recordings) ===")
print("good conditioning: dist_to_OWN goes DOWN and own_is_nearest goes UP; if dist_to_NEAREST_OTHER drops as much, impostors benefit too")
print(FE.round(3).to_string())

# ---------------- AUTHENTICATION: M0-M3 on identical test decisions ----------------
def bm(S):
    """best-match rule: only the top-scoring radio can be accepted"""
    out = np.full_like(S, -1.0); i = np.arange(len(S)); out[i, S.argmax(1)] = S[i, S.argmax(1)]; return out
SYSC = {"M0 natural 8 ft references": (None, False), "M1 conditioned refs (noise)": ("noise", False), "M1c conditioned refs (multipath + noise)": ("noise+multipath", False),
        "M2 natural + best match": (None, True), "M3 conditioned (noise) + best match": ("noise", True), "M3c conditioned (multipath + noise) + best match": ("noise+multipath", True)}
SC1, ROWC, PERC = {}, [], []
for nm, (v, b) in SYSC.items():
    yv, Sv, Rv, _ = scores_c(v, VAL_D); yu, Su, Ru, Lu = scores_c(v, UNSEEN); y6, S6, R6, _ = scores_c(v, [62])
    if b: Sv, Su, S6 = bm(Sv), bm(Su), bm(S6)
    SC1[nm] = dict(val=(yv, Sv), unseen=(yu, Su, Ru), d62=(y6, S6, R6))
    _, iv = gen_imp(yv, Sv); ops = {"1 % val FAR": thr_for_far(iv, 0.01), "0.1 % val FAR": thr_for_far(iv, 0.001)}
    if "M0" not in nm:
        t_ = global_at_gar(yv, Sv, C1_VGAR)
        if b and t_ < 0: t_ = Sv[Sv >= 0].min()          # best match cannot reach M0's GAR: accept every top match, never non-top claims
        ops["M0's val GAR"] = t_
    else: C1_VGAR = (gen_imp(yv, Sv)[0] >= ops["1 % val FAR"]).mean() * 100; ops["M0's val GAR"] = ops["1 % val FAR"]
    SC1[nm]["taus"] = ops
    for op, tau in ops.items():
        for tn, (y_, S_, R_) in [("unseen distances", (yu, Su, Ru)), ("62 ft", (y6, S6, R6))]:
            ROWC.append(dict(system=nm, test=tn, operating_point=op, val_GAR=(gen_imp(yv, Sv)[0] >= tau).mean() * 100, **ev(y_, S_, R_, tau)))
    for d in UNSEEN + [62]:
        y_, S_, R_, _ = scores_c(v, [d]); S_ = bm(S_) if b else S_
        PERC.append(dict(system=nm, distance=f"{d} ft", **{c: ev(y_, S_, R_, ops["M0's val GAR"])[c] for c in ["GAR", "FAR", "worst_pair_FAR", "worst_pair"]}))
RC = pd.DataFrame(ROWC).set_index(["test", "operating_point", "system"]).sort_index()
print(f"\n=== C1 AUTHENTICATION — enrolled at {ENR_D} ft only; thresholds from 38 ft; test = {UNSEEN} ft pooled, and 62 ft (%) ===")
print(RC.round(3).to_string())
print("\n=== C1 PER DISTANCE at M0's validation GAR (same genuine acceptance for every system) ===")
print(pd.DataFrame(PERC).pivot_table(index="system", columns="distance", values=["GAR", "FAR", "worst_pair_FAR"], sort=False).round(2).to_string())
def paired_c(a, b_, tn, op="M0's val GAR", nb=4000):
    y_, SA, R_ = SC1[a][tn]; _, SB, _ = SC1[b_][tn]; AA, AB = SA >= SC1[a]["taus"][op], SB >= SC1[b_]["taus"][op]
    i = np.arange(len(y_)); mk = np.ones_like(AA, bool); mk[i, y_] = False; codes, uniq = pd.factorize(R_)
    Bi = np.random.default_rng(0).integers(0, len(uniq), (nb, len(uniq)))
    def rr(A_):
        g = np.bincount(codes, A_[i, y_].astype(float)); gn = np.bincount(codes); f = np.bincount(codes, (A_ & mk).sum(1)); fn = np.bincount(codes, mk.sum(1))
        return g[Bi].sum(1) / gn[Bi].sum(1) * 100, f[Bi].sum(1) / fn[Bi].sum(1) * 100
    gA, fA = rr(AA); gB, fB = rr(AB)
    return dict(system=a, test=tn, dGAR=f"{np.mean(gA - gB):+.2f} ({np.percentile(gA - gB, 2.5):+.2f} to {np.percentile(gA - gB, 97.5):+.2f})",
                dFAR=f"{np.mean(fA - fB):+.3f} ({np.percentile(fA - fB, 2.5):+.3f} to {np.percentile(fA - fB, 97.5):+.3f})", FAR_lower_significant=bool(np.percentile(fA - fB, 97.5) < 0))
PC = pd.DataFrame([paired_c(a, "M0 natural 8 ft references", tn) for a in SYSC if not a.startswith("M0") for tn in ["unseen", "d62"]])
print("\n=== C1 vs M0 at the SAME validation GAR — paired difference (mean and 95 % CI over recordings) ===")
print(PC.set_index(["test", "system"]).to_string())
RC.to_csv(os.path.join(WORK, "C1_results.csv")); FE.to_csv(os.path.join(WORK, "C1_feasibility.csv")); PC.to_csv(os.path.join(WORK, "C1_paired.csv"))
