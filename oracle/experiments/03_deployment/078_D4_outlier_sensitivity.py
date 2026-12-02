"""D4. Sensitivity check: S3 with vs without the outlier enrollment recording (3123D58, 2 ft, run 1)

Stage D4 of the ORACLE authentication pipeline (stage 78 of 82 in run order).
Source: notebook cell(s) 113, 114, 115, 116. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== D4. SENSITIVITY CHECK: S3 with vs without the outlier enrollment recording (3123D58, 2 ft, run 1) =====================
# Main results stay unchanged; this only asks "does one odd enrollment recording drive the D58<->D79 confusion?"
assert "ev" in globals(), "run P0 first"
repS, _, nS = cfg("S3"); BAD = ("3123D58", 2, 1); a58, a79 = S2I["3123D58"], S2I["3123D79"]
def win_scores(model, ds):
    Y, S, R = [], [], []
    for k in keys(ds):
        A = arr(k, repS); st = np.arange(0, len(A) - nS + 1, nS)
        if not len(st): continue
        S.append(model(np.stack([A[s:s + nS].mean(0) for s in st]))); Y.append(np.full(len(st), S2I[k[0]])); R += [f"{k[0]}|{k[1]}|{k[2]}"] * len(st)
    return np.concatenate(Y), np.concatenate(S), np.array(R)
SR = []
for nm, gk in [("all enrollment recordings (paper)", keys(D_GAL)), ("without D58 2 ft run 1", [k for k in keys(D_GAL) if tuple(k) != BAD])]:
    mdl = fit_scorer(BASE, IDENT, gk, repS, nS, "all")[0]
    yv, Sv, _ = win_scores(mdl, D_VAL); yt, St, Rt = win_scores(mdl, D_TEST); _, iv = gen_imp(yv, Sv)
    for far in [0.01, 0.001]:
        A = St >= thr_for_far(iv, far); m = ev(yt, np.where(A, 1.0, 0.0), Rt, 0.5); ACC, ATT = pair_counts(yt, A)
        SR.append(dict(enrollment=nm, target=f"{far*100:g} % val FAR", GAR=m["GAR"], FAR=m["FAR"], worst_pair=m["worst_pair_FAR"],
                       pairs_accepted=m["pairs_accepted"], D58_as_D79=f"{ACC[a58, a79]}/{ATT[a58]}", D79_as_D58=f"{ACC[a79, a58]}/{ATT[a79]}"))
print("=== D4. SENSITIVITY TO ONE OUTLIER ENROLLMENT RECORDING — S3 test (%) ===")
print(pd.DataFrame(SR).set_index(["target", "enrollment"]).round(3).to_string())
print("-> the 'all enrollment recordings' rows must match the paper's S3 numbers (98.52 / 0.745 and 95.57 / 0.113).")

gk_all = keys(D_GAL); gk_cut = [k for k in gk_all if tuple(k) != BAD]
print("enrollment recordings:", len(gk_all), "->", len(gk_cut), "(should drop by exactly 1)")
m_all = fit_scorer(BASE, IDENT, gk_all, repS, nS, "all")[0]; m_cut = fit_scorer(BASE, IDENT, gk_cut, repS, nS, "all")[0]
_, Sa, _ = win_scores(m_all, D_TEST); _, Sc, _ = win_scores(m_cut, D_TEST)
print("largest change in any test score:", float(np.abs(Sa - Sc).max()), "| average change:", float(np.abs(Sa - Sc).mean()))

for k in [BAD, ("3123D58", 2, 2)]:
    A = arr(k, repS)
    print(k, "| packets received:", len(A), "| SNR:", round(float(INFO[k]["snr_db"]), 1), "dB",
          "| windows used by S3 (256):", len(feats(k, repS, nS, max(1, nS // 8))),
          "| S2 (128):", len(feats(k, repS, 128, 16)), "| S1 (64):", len(feats(k, repS, 64, 8)))

for sc in ["S1", "S2", "S3"]:
    for ds, nm in [(D_VAL, "validation"), (D_TEST, "test")]:
        _, _, R = scores_m(BASE, sc, ds); print(sc, nm, "| windows from the failed capture:", int((R == "3123D58|2|1").sum()))
