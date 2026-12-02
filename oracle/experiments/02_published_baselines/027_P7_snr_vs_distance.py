"""P7. IS IT JUST SNR? real 62 ft vs 56 ft recordings degraded to the SAME SNR

Stage P7 of the ORACLE authentication pipeline (stage 27 of 82 in run order).
Source: notebook cell(s) 38. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== P7. IS IT JUST SNR? real 62 ft vs 56 ft recordings degraded to the SAME SNR =====================
# For every radio and run, the 56 ft recording is degraded with white Gaussian noise to the SNR MEASURED on the same radio's
# 62 ft recording (same run), then passed through the SAME receiver (section 2). One correction step makes the measured SNR
# of the degraded copy match the target. The S3b model (enrolled 2-50 ft) and its 38 ft thresholds are used unchanged.
# Degraded copies stay grouped with their source recording. ~5 min (32 recordings x 2 passes, 2 M samples each).
import zlib
N7 = min(N_READ, 2_000_000)
def receiver7(x):
    t1, q = detect_frames(x); t1 = t1[(q > 0.5) & (t1 >= 192)]
    if len(t1) < 0.6 * (len(x) // P0):
        t2, q2 = robust_frames(x); t2 = t2[q2 > 0.2]
        if len(t2) > len(t1): t1 = t2
    if len(t1) < 2: return None, np.nan
    sp = int(np.median(np.diff(t1))); K = int(max(8, min(K_MAX, (sp - 320) // 80 - 1))); t1 = t1[t1 + 128 + 80 * max(K, K1) + 80 < len(x)]
    cf2, mod, evm, snr = frame_features_v2(x, t1, K)
    if snr < 10: cf2, mod, evm, snr = frame_features_v2(x, t1, K, w_avg=8)
    return cf2, snr
def degrade(x, snr_now, snr_target, rng, scale=1.0):
    p = np.mean(np.abs(x) ** 2); ps = p / (1 + 10 ** (-snr_now / 10))
    add = max(ps * (10 ** (-snr_target / 10) - 10 ** (-snr_now / 10)), 0) * scale
    return (x + np.sqrt(add / 2) * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))).astype(np.complex64)
deg_cache = os.path.join(WORK, f"P7_degraded56_{N7}.npz")
DEG = np.load(deg_cache, allow_pickle=True)["DEG"].item() if os.path.exists(deg_cache) else {}
paths = {(r.serial, r.dist, r.run): r.path for r in man.itertuples()}
for k in tqdm([k for k in keys([56]) if k not in DEG], desc="degrading 56 ft to the 62 ft SNR"):
    k62 = (k[0], 62, k[2])
    if k62 not in INFO or not np.isfinite(INFO[k62].get("snr_db", np.nan)): continue
    x = np.asarray(np.memmap(paths[k], dtype=np.complex128, mode="r")[:N7]).astype(np.complex64); rng = np.random.default_rng(zlib.crc32(str(k).encode()))
    s0, tgt = float(INFO[k]["snr_db"]), float(INFO[k62]["snr_db"]); xd = degrade(x, s0, tgt, rng); cf2, snr = receiver7(xd)
    if cf2 is not None and np.isfinite(snr) and abs(snr - tgt) > 0.5:      # one correction step on the measured SNR
        xd = degrade(x, s0, tgt, np.random.default_rng(zlib.crc32(str(k).encode())), scale=10 ** ((snr - tgt) / 10)); cf2, snr = receiver7(xd)
    DEG[k] = dict(cf2=cf2, snr_target=tgt, snr_measured=snr, snr_source=s0); np.savez(deg_cache, DEG=np.array(DEG, dtype=object))
rep, _, n = cfg("S3"); fs_, sl_ = REPS[rep]
def score_sets(M):
    T = transform_for(M, "S3b", rep, n); f, _, _ = fit_scorer(M, T, keys(GAL62), rep, n, "all")
    yv, Sv, _ = scores_m(M, "S3b", D_VAL); _, iv = gen_imp(yv, Sv); tau = thr_for_far(iv, 0.01); out = {}
    sets = {"real 62 ft": [(k, arr(k, rep)) for k in keys([62])], "56 ft natural": [(k, arr(k, rep)) for k in keys([56])],
            "56 ft degraded to the 62 ft SNR": [(k, (DEG[k]["cf2"] if sl_ is None else DEG[k]["cf2"][:, sl_]).astype(np.float64)) for k in keys([56]) if k in DEG and k not in SKIP7]}
    for nm, items in sets.items():
        Y, S, R = [], [], []
        for k, A in items:
            Q = grp_arr(A, n)
            if len(Q): S.append(f(Q)); Y.append(np.full(len(Q), S2I[k[0]])); R += [f"{k[0]}|{k[1]}|{k[2]}"] * len(Q)
        if S: out[nm] = dict(**{c: ev(np.concatenate(Y), np.concatenate(S), np.array(R), tau)[c] for c in ["acc", "AUC", "GAR", "FAR", "worst_pair_FAR", "pairs_accepted", "decisions"]})
    return out
SN = pd.DataFrame(DEG).T[["snr_source", "snr_target", "snr_measured"]].astype(float)
SKIP7 = {k for k, v in DEG.items() if not (v["snr_target"] < v["snr_source"] - 0.5) or v["cf2"] is None}   # noise cannot RAISE the SNR
print(f"degraded copies used: {len(DEG) - len(SKIP7)} of {len(DEG)} (excluded: 62 ft SNR not below the 56 ft SNR, or no frames); "
      f"mean |measured - target| on the used copies = {np.nanmean([abs(v['snr_measured'] - v['snr_target']) for k, v in DEG.items() if k not in SKIP7]):.2f} dB")
SN = SN[[k not in SKIP7 for k in SN.index]]
print("=== P7. SNR (dB): 56 ft source, 62 ft target (same radio and run), degraded copy as measured by the receiver ===")
print(SN.describe().loc[["mean", "std", "min", "max"]].round(2).to_string())
P7T = pd.DataFrame({(M_, s): v for M_ in [BASE["name"]] for s, v in score_sets(METHODS[M_]).items()}).T
print("\n=== P7. S3b model (enrolled 2-50 ft), threshold 1 % FAR on 38 ft — TEST (%) ===")
print(P7T.round(3).to_string())
# do the traits move the same way as at real 62 ft?  shift from 56 ft natural, per radio, in between-radio units
mu56 = {s: np.mean([arr(k, rep).mean(0) for k in keys([56]) if k[0] == s], 0) for s in SER}; sb7 = np.std(np.stack(list(mu56.values())), 0) + 1e-12
rs = [(np.mean([arr(k, rep).mean(0) for k in keys([62]) if k[0] == s], 0) - mu56[s]) / sb7 for s in SER]
ds_ = [(np.mean([(DEG[k]["cf2"] if sl_ is None else DEG[k]["cf2"][:, sl_]).mean(0) for k in keys([56]) if k[0] == s and k in DEG and k not in SKIP7] or [mu56[s]], 0) - mu56[s]) / sb7 for s in SER]
rs, ds_ = np.array(rs), np.array(ds_)
P7S = pd.DataFrame(dict(real_62_shift=np.median(np.abs(rs), 0), degraded_shift=np.median(np.abs(ds_), 0),
                        corr_per_radio=[np.corrcoef(rs[:, j], ds_[:, j])[0, 1] if rs[:, j].std() > 0 and ds_[:, j].std() > 0 else np.nan for j in range(rs.shape[1])]), index=NAMES)
print("\n=== P7. TRAIT SHIFT FROM 56 ft: real 62 ft vs 56 ft degraded to the same SNR (1.0 = typical gap between radios; corr = same direction per radio) ===")
print(P7S.round(2).to_string())
print("-> similar results AND similar shifts = SNR explains the 62 ft drop; different = other propagation / hardware effects matter.")
P7T.to_csv(os.path.join(WORK, "P7_snr_vs_distance.csv")); P7S.to_csv(os.path.join(WORK, "P7_trait_shift.csv"))
