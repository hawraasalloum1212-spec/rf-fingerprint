"""A7. SAME-GAR COMPARISON: T3 vs a STRICTER GLOBAL THRESHOLD (run after A6)

Stage A7 of the ORACLE authentication pipeline (stage 14 of 82 in run order).
Source: notebook cell(s) 24. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== A7. SAME-GAR COMPARISON: T3 vs a STRICTER GLOBAL THRESHOLD (run after A6) =====================
# Question: does T3 lower FAR because of the competitor margin, or only because it is stricter (lower GAR)?
# For every scenario and FAR target we compare T3 with a GLOBAL threshold that accepts the same share of genuine attempts:
#   G*  = global threshold matched to T3's GAR on 38 ft VALIDATION (the fair, deployable comparison: chosen before test)
#   G** = global threshold matched to T3's GAR on TEST (descriptive only: "where is the global rule's curve at T3's GAR?")
# Same model, same scores, same test decisions. Paired 95 % CIs resample whole recordings (both systems on the same resample).
assert all(v in globals() for v in ["VAL", "calibrate", "evaluate", "accept", "SCN"]), "run the A6 cell first"
def gen_scores(y, S): return S[np.arange(len(y)), y]
def global_at_gar(y, S, gar):
    """strictest global threshold whose GAR on (y, S) is >= gar"""
    g = np.sort(gen_scores(y, S))[::-1]; k = int(np.clip(np.ceil(gar / 100 * len(g) - 1e-9), 1, len(g))); return g[k - 1]
def rates(y, S, tau, delta):
    A = accept(S, tau, delta); i = np.arange(len(y)); mk = np.ones_like(A, bool); mk[i, y] = False
    return A[i, y].mean() * 100, A[mk].mean() * 100
def per_rec(y, S, R, tau, delta, codes, nrec):
    A = accept(S, tau, delta); i = np.arange(len(y)); mk = np.ones_like(A, bool); mk[i, y] = False
    return (np.bincount(codes, A[i, y].astype(float), nrec), np.bincount(codes, minlength=nrec).astype(float),
            np.bincount(codes, (A & mk).sum(1).astype(float), nrec), np.bincount(codes, mk.sum(1).astype(float), nrec))
def paired_diff(y, S, R, sysA, sysB, nb=4000, seed=0):
    codes, uniq = pd.factorize(R); n = len(uniq); B = np.random.default_rng(seed).integers(0, n, (nb, n))
    a, b = per_rec(y, S, R, *sysA, codes, n), per_rec(y, S, R, *sysB, codes, n)
    gA, gB = a[0][B].sum(1) / a[1][B].sum(1) * 100, b[0][B].sum(1) / b[1][B].sum(1) * 100
    fA, fB = a[2][B].sum(1) / a[3][B].sum(1) * 100, b[2][B].sum(1) / b[3][B].sum(1) * 100
    ci = lambda x: f"{np.percentile(x, 2.5):+.3f} to {np.percentile(x, 97.5):+.3f}"
    return dict(dGAR_CI=ci(gA - gB), dFAR_CI=ci(fA - fB), share_T3_FAR_lower=(fA < fB).mean() * 100)

ROWS7, CMP7 = [], []
for sc_, name, sfun, gal, tds in SCN:
    yv, Sv, Rv, yt, St, Rt = VAL[sc_]
    for far in [0.01, 0.001]:
        cal, nj, delta = calibrate(yv, Sv, far); ones = np.ones(len(SER))
        t3 = cal["T3"]; g = cal["G"]
        vg3, vf3 = rates(yv, Sv, *t3)
        gs = (ones * global_at_gar(yv, Sv, vg3), None)                              # matched on validation (fair)
        tg3, _ = rates(yt, St, *t3)
        gss = (ones * global_at_gar(yt, St, tg3), None)                             # matched on test (descriptive)
        for sname, sy in [("G global (A1/A2)", g), ("T3 shrunk + margin", t3), ("G* global, same VALIDATION GAR as T3", gs),
                          ("G** global, same TEST GAR as T3 (descriptive)", gss)]:
            vg, vf = rates(yv, Sv, *sy); met, _, _, _ = evaluate(yt, St, Rt, *sy)
            ROWS7.append(dict(scenario=name, target_FAR=f"{far*100:g} %", system=sname, global_tau=(sy[0][0] if sy[1] is None and sname[0] == "G" else np.nan),
                              val_GAR=vg, val_FAR=vf, **{k: met[k] for k in ["GAR", "GAR_CI", "FAR", "FAR_CI", "worst_pair_FAR", "worst_pair", "worst_acc_att", "pairs_accepted"]}))
        for ref_name, ref in [("G* (validation-matched)", gs), ("G** (test-matched, descriptive)", gss)]:
            gT, fT = rates(yt, St, *t3); gR, fR = rates(yt, St, *ref)
            CMP7.append(dict(scenario=name, target_FAR=f"{far*100:g} %", compared_with=ref_name, T3_GAR=gT, ref_GAR=gR, T3_FAR=fT, ref_FAR=fR,
                             **paired_diff(yt, St, Rt, t3, ref)))
R7 = pd.DataFrame(ROWS7).set_index(["scenario", "target_FAR", "system"])
print("=== A7. T3 vs GLOBAL THRESHOLDS AT THE SAME GAR — test results (%); val_ = 38 ft validation ===")
print(R7.round(3).to_string())
C7 = pd.DataFrame(CMP7).set_index(["scenario", "target_FAR", "compared_with"])
print("\n=== A7. PAIRED DIFFERENCES T3 minus the matched global threshold (test; 95 % CI from resampling whole recordings) ===")
print("dFAR < 0 with a CI entirely below 0 = T3 accepts fewer impostors at the same genuine acceptance -> the margin itself helps.")
print("dFAR CI containing 0 = no evidence that T3 is better than simply a stricter global threshold.")
print(C7.round(3).to_string())
n_gen = {sc_: (len(VAL[sc_][0]), len(VAL[sc_][3])) for sc_, *_ in SCN}
print(f"\nresolution: genuine decisions (validation, test) per scenario = {n_gen}; one validation genuine decision moves val_GAR by "
      f"{100 / n_gen['S3'][0]:.2f} points in S3, so the validation match is approximate.")
R7.to_csv(os.path.join(WORK, "auth_A7_same_gar.csv")); C7.to_csv(os.path.join(WORK, "auth_A7_paired.csv"))
