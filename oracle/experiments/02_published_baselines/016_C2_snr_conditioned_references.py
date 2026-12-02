"""C2. SNR-CONDITIONED REFERENCES WITH SEVERAL ENROLLMENT DISTANCES (your idea + the paper's enrollment)

Stage C2 of the ORACLE authentication pipeline (stage 16 of 82 in run order).
Source: notebook cell(s) 26. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== C2. SNR-CONDITIONED REFERENCES WITH SEVERAL ENROLLMENT DISTANCES (your idea + the paper's enrollment) =====================
# Enrollment = the paper's galleries: S3 = 2, 14, 26, 50, 62 ft (16 radios, both runs); S3b = 2, 14, 26, 50 ft.
# For a probe whose MEASURED SNR is s, every enrollment recording that is cleaner than s is degraded to s (white noise, or
# multipath + noise) and passed through the SAME receiver; recordings already at or below s are used as they are. The probe
# is then scored by an LDA trained on these conditioned references. In practice a fixed grid of SNR levels is precomputed and
# each probe uses the level closest to its measured SNR (the receiver measures it; no claimed distance is trusted).
# Systems (identical test decisions; thresholds from 38 ft only; packet count / features = the paper's S3 configuration):
#   B0 the paper's baseline (natural references) | C2 conditioned (noise) | C2c conditioned (multipath + noise) | + best match
# Reported at 1 % and 0.1 % validation FAR and at the baseline's validation GAR (fairness check), with paired CIs vs B0.
# Run after P0. First run ~1-1.5 h (about 160 enrollment recordings x up to 4 SNR levels; progress is saved on Drive every 5
# recordings, so if Colab stops, just run the cell again and it continues where it stopped).
import zlib
assert "ev" in globals() and "BASE_VGAR" in globals(), "run P0 first"
def decide(Z, name):                                                     # the receiver's symbol decision (A5 reused this name)
    P = CONST[name]; flat = Z.reshape(-1)
    if name == "BPSK": return np.where(flat.real >= 0, 1, -1).astype(complex).reshape(Z.shape)
    if name == "QPSK": return ((np.sign(flat.real) + 1j * np.sign(flat.imag)) / np.sqrt(2)).reshape(Z.shape)
    lv = np.unique(P.real); q = lambda a: lv[np.abs(a[:, None] - lv[None]).argmin(1)]
    return (q(flat.real) + 1j * q(flat.imag)).reshape(Z.shape)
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
rep2, _, n2 = cfg("S3"); fs2, sl2 = REPS[rep2]
N_AUG2 = min(N_READ, max(4_000_000, int((n2 + 64) * P0)))               # enough frames for several training groups of n2 packets
LEVELS2 = [22, 18, 14, 10]
VARIANTS2 = ["noise"]                     # add "noise+multipath" in a second run if you want it (another ~1 h; the noise part is cached)
c2_cache = os.path.join(WORK, f"C2_conditioned_gallery_{N_AUG2}.npz")
AUG2 = np.load(c2_cache, allow_pickle=True)["AUG2"].item() if os.path.exists(c2_cache) else {}
paths = {(r.serial, r.dist, r.run): r.path for r in man.itertuples()}
snr_of = lambda k: float(INFO[k]["snr_db"])
for v in VARIANTS2:                                                     # noise first for everything, then multipath (resumable)
    todo = [k for k in keys(D_GAL) if any((k, L, v) not in AUG2 for L in LEVELS2 if L < snr_of(k) - 0.5)]
    for i, k in enumerate(tqdm(todo, desc=f"conditioning the enrollment recordings ({v})")):
        x = np.asarray(np.memmap(paths[k], dtype=np.complex128, mode="r")[:N_AUG2]).astype(np.complex64)
        for L in LEVELS2:
            if L >= snr_of(k) - 0.5 or (k, L, v) in AUG2: continue          # already as noisy as level L: natural features are used
            rng = np.random.default_rng(zlib.crc32(str((k, L, v)).encode())); xx = multipath_c(x, rng) if v == "noise+multipath" else x
            cf2, snr = receiver_c(degrade_c(xx, snr_of(k), L, rng)); AUG2[(k, L, v)] = None if cf2 is None else dict(cf2=cf2, snr=snr)
        if (i + 1) % 5 == 0 or i == len(todo) - 1: np.savez(c2_cache, AUG2=np.array(AUG2, dtype=object))
def feat2(k, L, v):
    """features of enrollment recording k as seen at level L (natural if it is already that noisy or no copy exists)"""
    e = AUG2.get((k, L, v)) if (v is not None and L is not None) else None
    if e is None: return arr(k, rep2)
    return (e["cf2"] if sl2 is None else e["cf2"][:, sl2]).astype(np.float64)
LEV2 = {v: {L: float(np.nanmedian([e["snr"] for (k_, L_, v_), e in AUG2.items() if L_ == L and v_ == v and e is not None] or [np.nan])) for L in LEVELS2} for v in VARIANTS2}
print("measured SNR of the conditioned copies at each level (target -> median measured, dB):"); print(pd.DataFrame(LEV2).round(1).to_string())
TOP2 = {v: max([s for s in LEV2[v].values() if np.isfinite(s)] or [np.inf]) for v in VARIANTS2}
def level2(v, snr):
    if v is None or not np.isfinite(snr) or snr >= TOP2[v] + 1.5: return None   # probe cleaner than every level: natural references
    lv = {L: s for L, s in LEV2[v].items() if np.isfinite(s)}
    return min(lv, key=lambda L: abs(lv[L] - snr)) if lv else None
_C2M = {}
def model2(gal, v, L):
    key = (tuple(gal), v, L)
    if key not in _C2M:
        ks = keys(gal); G = [grp_arr(feat2(k, L, v), n2, max(1, n2 // 8)) for k in ks]
        X = np.concatenate(G); y = np.concatenate([np.full(len(g), S2I[k[0]]) for g, k in zip(G, ks)])
        sc = StandardScaler().fit(X); m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(sc.transform(X), y)
        def f(Q, m=m, sc=sc): out = np.zeros((len(Q), len(SER))); out[:, m.classes_] = m.predict_proba(sc.transform(Q)); return out
        _C2M[key] = (f, sc, np.stack([sc.transform(X)[y == c].mean(0) for c in range(len(SER))]))
    return _C2M[key]
def scores2(gal, v, ds):
    Y, S, R = [], [], []
    for k in keys(ds):
        Q = grp_arr(arr(k, rep2), n2)
        if not len(Q): continue
        f = model2(gal, v, level2(v, snr_of(k)))[0]
        S.append(f(Q)); Y.append(np.full(len(Q), S2I[k[0]])); R += [f"{k[0]}|{k[1]}|{k[2]}"] * len(Q)
    return np.concatenate(Y), np.concatenate(S), np.array(R)
def bm2(S):
    out = np.full_like(S, -1.0); i = np.arange(len(S)); out[i, S.argmax(1)] = S[i, S.argmax(1)]; return out

# ---- check: B0 here must equal the paper's baseline (same gallery, same packets, natural references) ----
yb, Sb, _ = scores2(D_GAL, None, D_TEST); yb0, Sb0, _ = scores_m(BASE, "S3", D_TEST)
print("B0 identical to the paper's S3 baseline:", bool(np.allclose(Sb, Sb0) and (yb == yb0).all()))

# ---- feasibility: does conditioning bring each radio's references closer to ITS real recordings at every distance? ----
FE2 = []
for d, gal in [(d, D_GAL) for d in D_TEST] + [(62, GAL62)]:
    for v in [None] + VARIANTS2:
        own, oth, top = [], [], []
        for k in keys([d]):
            _, sc, C = model2(gal, v, level2(v, snr_of(k))); z = sc.transform(arr(k, rep2).mean(0, keepdims=True))[0]
            dd = np.linalg.norm(C - z, axis=1); t = S2I[k[0]]; own.append(dd[t]); oth.append(np.min(np.delete(dd, t))); top.append(dd.argmin() == t)
        FE2.append(dict(distance=f"{d} ft", references="natural (paper)" if v is None else f"conditioned ({v})", dist_to_OWN=np.median(own),
                        dist_to_NEAREST_OTHER=np.median(oth), own_is_nearest=np.mean(top) * 100, median_probe_SNR=np.median([snr_of(k) for k in keys([d])])))
FE2 = pd.DataFrame(FE2).set_index(["distance", "references"])
print("\n=== C2 FEASIBILITY (standardized units, median over recordings): conditioning helps if dist_to_OWN falls more than dist_to_NEAREST_OTHER ===")
print(FE2.round(3).to_string())

# ---- authentication ----
SYS2 = {"B0 paper baseline (natural refs)": (None, False), "C2 conditioned refs (noise)": ("noise", False),
        "C2c conditioned refs (multipath + noise)": ("noise+multipath", False), "B0 + best match": (None, True),
        "C2 + best match": ("noise", True), "C2c + best match": ("noise+multipath", True)}
SYS2 = {k_: v_ for k_, v_ in SYS2.items() if v_[0] is None or v_[0] in VARIANTS2}
SC2, ROW2, PER2 = {}, [], []
for scn, gal, tds in [("S3 8-56 ft", D_GAL, D_TEST), ("S3b 62 ft (exploratory)", GAL62, [62])]:
    sk = "S3" if scn.startswith("S3 ") else "S3b"
    for nm, (v, b) in SYS2.items():
        yv, Sv, _ = scores2(gal, v, D_VAL); yt, St, Rt = scores2(gal, v, tds)
        if b: Sv, St = bm2(Sv), bm2(St)
        _, iv = gen_imp(yv, Sv); ops = {"1 % val FAR": thr_for_far(iv, 0.01), "0.1 % val FAR": thr_for_far(iv, 0.001)}
        t_ = global_at_gar(yv, Sv, BASE_VGAR[sk])
        if b and t_ < 0: t_ = Sv[Sv >= 0].min()                          # best match cannot reach that GAR: accept every top match only
        ops["baseline's val GAR"] = t_; SC2[(scn, nm)] = (yt, St, Rt, ops)
        for op, tau in ops.items():
            ROW2.append(dict(test=scn, operating_point=op, system=nm, val_GAR=(gen_imp(yv, Sv)[0] >= tau).mean() * 100, **ev(yt, St, Rt, tau)))
        if sk == "S3":
            for d in D_TEST:
                y_, S_, R_ = scores2(gal, v, [d]); S_ = bm2(S_) if b else S_
                PER2.append(dict(system=nm, distance=f"{d} ft", **{c: ev(y_, S_, R_, ops["1 % val FAR"])[c] for c in ["GAR", "FAR", "worst_pair_FAR", "worst_pair"]}))
        else:
            PER2.append(dict(system=nm, distance="62 ft", **{c: ev(yt, St, Rt, ops["1 % val FAR"])[c] for c in ["GAR", "FAR", "worst_pair_FAR", "worst_pair"]}))
R2 = pd.DataFrame(ROW2).set_index(["test", "operating_point", "system"])
print("\n=== C2 AUTHENTICATION — paper galleries, thresholds from 38 ft, TEST (%) ===")
print(R2.round(3).to_string())
print("\n=== C2 PER DISTANCE, 1 % validation FAR (%) ===")
print(pd.DataFrame(PER2).pivot_table(index="system", columns="distance", values=["GAR", "FAR", "worst_pair_FAR"], sort=False).round(2).to_string())
def paired2(scn, a, b_="B0 paper baseline (natural refs)", op="baseline's val GAR", nb=4000):
    y_, SA, R_, oa = SC2[(scn, a)]; _, SB, _, ob = SC2[(scn, b_)]; AA, AB = SA >= oa[op], SB >= ob[op]
    i = np.arange(len(y_)); mk = np.ones_like(AA, bool); mk[i, y_] = False; codes, uniq = pd.factorize(R_)
    Bi = np.random.default_rng(0).integers(0, len(uniq), (nb, len(uniq)))
    def rr(A_):
        g = np.bincount(codes, A_[i, y_].astype(float)); gn = np.bincount(codes); f = np.bincount(codes, (A_ & mk).sum(1)); fn = np.bincount(codes, mk.sum(1))
        return g[Bi].sum(1) / gn[Bi].sum(1) * 100, f[Bi].sum(1) / fn[Bi].sum(1) * 100
    gA, fA = rr(AA); gB, fB = rr(AB); ci = lambda x: f"{np.mean(x):+.3f} ({np.percentile(x, 2.5):+.3f} to {np.percentile(x, 97.5):+.3f})"
    return dict(test=scn, system=a, dGAR=ci(gA - gB), dFAR=ci(fA - fB), FAR_lower_significant=bool(np.percentile(fA - fB, 97.5) < 0),
                GAR_not_lower=bool(np.percentile(gA - gB, 2.5) > -1.0))
P2T = pd.DataFrame([paired2(scn, a) for scn in ["S3 8-56 ft", "S3b 62 ft (exploratory)"] for a in SYS2 if a != "B0 paper baseline (natural refs)"])
print("\n=== C2 vs the paper baseline at the SAME validation GAR — paired differences, mean (95 % CI over recordings) ===")
print(P2T.set_index(["test", "system"]).to_string())
R2.to_csv(os.path.join(WORK, "C2_results.csv")); FE2.to_csv(os.path.join(WORK, "C2_feasibility.csv")); P2T.to_csv(os.path.join(WORK, "C2_paired.csv"))
