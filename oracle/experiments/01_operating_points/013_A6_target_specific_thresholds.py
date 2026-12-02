"""A6. TARGET-SPECIFIC THRESHOLDS + COMPETITOR MARGIN (A1/A2 model unchanged)

Stage A6 of the ORACLE authentication pipeline (stage 13 of 82 in run order).
Source: notebook cell(s) 23. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== A6. TARGET-SPECIFIC THRESHOLDS + COMPETITOR MARGIN (A1/A2 model unchanged) =====================
import warnings; warnings.filterwarnings("ignore", message="All-NaN slice")
if "thr_for_far" not in globals():
    def thr_for_far(imp, far):
        s = np.sort(imp)[::-1]; k = int(np.floor(far * len(s))); return np.nextafter(s[k], np.inf) if k < len(s) else -np.inf
GAL62 = [d for d in D_GAL if d != 62]; EPS = 1e-12; GEN_BUDGET = 2.0
lg = lambda p: np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS))); ilg = lambda z: 1 / (1 + np.exp(-z))
def margins(S):
    M = np.empty_like(S)
    for j in range(S.shape[1]): M[:, j] = S[:, j] - np.delete(S, j, 1).max(1)
    return M
SCN = [("S1", "S1 same recording", "S1", D_GAL, D_TEST), ("S2", "S2 new recording", "S2", D_GAL, D_TEST),
       ("S3", "S3 never-enrolled distance", "S3", D_GAL, D_TEST), ("S3b", "S3b 62 ft (exploratory)", "S3", GAL62, [62])]
A1_REF = {("S1", 0.01): (99.789, 0.302, 10.526), ("S2", 0.01): (99.789, 2.765, 16.667), ("S3", 0.01): (98.523, 0.745, 46.667),
          ("S3b", 0.01): (58.889, 4.370, 100.0), ("S1", 0.001): (99.789, 0.028, 3.448), ("S2", 0.001): (99.474, 0.688, 10.0),
          ("S3", 0.001): (95.570, 0.113, 10.0), ("S3b", 0.001): (48.889, 1.852, 100.0)}   # GAR, FAR, worst pair from your A1 run
def calibrate(yv, Sv, far):
    mk = np.ones_like(Sv, bool); mk[np.arange(len(yv)), yv] = False; tg = thr_for_far(Sv[mk], far)
    t1, t2, nj = np.full(len(SER), tg), np.full(len(SER), tg), np.zeros(len(SER), int)
    for j in range(len(SER)):
        I = Sv[yv != j, j]; nj[j] = len(I)
        if not len(I) or not (yv == j).any(): continue
        t1[j] = thr_for_far(I, far); w = nj[j] / (nj[j] + 1 / far)
        t2[j] = ilg(w * lg(min(t1[j], 1 - EPS)) + (1 - w) * lg(tg))
    Mv = margins(Sv); gm = Mv[np.arange(len(yv)), yv]; ok2 = Sv[np.arange(len(yv)), yv] >= t2[yv]; base = ok2.mean() * 100
    delta = -1.0
    for d in np.sort(np.unique(np.r_[-1.0, gm]))[::-1]:                           # strictest margin within the GAR budget
        if (ok2 & (gm >= d)).mean() * 100 >= base - GEN_BUDGET: delta = d; break
    return dict(G=(np.full(len(SER), tg), None), T1=(t1, None), T2=(t2, None), T3=(t2, delta)), nj, delta
def accept(S, tau, delta):
    A = S >= tau[None, :]
    return A & (margins(S) >= delta) if delta is not None else A
def evaluate(y, S, R, tau, delta, rng_seed=0):
    A = accept(S, tau, delta); i = np.arange(len(y)); g = A[i, y]; mk = np.ones_like(A, bool); mk[i, y] = False
    acc_n = np.zeros((len(SER), len(SER)), int); att = np.zeros(len(SER), int)
    for t in np.unique(y): acc_n[t] = A[y == t].sum(0); att[t] = (y == t).sum()
    rate = np.where(att[:, None] > 0, acc_n / np.maximum(att[:, None], 1), np.nan); np.fill_diagonal(rate, np.nan)
    w = np.unravel_index(np.nanargmax(rate), rate.shape)
    codes, uniq = pd.factorize(R); B = np.random.default_rng(rng_seed).integers(0, len(uniq), (2000, len(uniq)))
    gh, gn = np.bincount(codes, g.astype(float)), np.bincount(codes); ih, inn = np.bincount(codes, (A & mk).sum(1)), np.bincount(codes, mk.sum(1))
    GB, FB = gh[B].sum(1) / gn[B].sum(1) * 100, ih[B].sum(1) / inn[B].sum(1) * 100
    pt = {SER[t]: g[y == t].mean() * 100 for t in np.unique(y)}
    return dict(acc=(S.argmax(1) == y).mean() * 100, GAR=g.mean() * 100, GAR_CI=f"{np.percentile(GB, 2.5):.1f}-{np.percentile(GB, 97.5):.1f}",
                FRR=100 - g.mean() * 100, FAR=A[mk].mean() * 100, FAR_CI=f"{np.percentile(FB, 2.5):.2f}-{np.percentile(FB, 97.5):.2f}",
                worst_pair_FAR=np.nanmax(rate) * 100, worst_pair=(f"{SER[w[0]]} as {SER[w[1]]}" if np.nanmax(rate) > 0 else "none"),
                worst_acc_att=f"{acc_n[w]}/{att[w[0]]}", pairs_accepted=int(((acc_n > 0) & ~np.eye(len(SER), dtype=bool)).sum())), pt, acc_n, att

SYS = {"G": "G global (A1/A2)", "T1": "T1 target-specific", "T2": "T2 target-specific, shrunk", "T3": "T3 shrunk + margin"}
ROWS, PT, PAIRS, CALS, VAL = [], {}, {}, [], {}
for sc_, name, sfun, gal, tds in SCN:
    rep, kind, n = CHOSEN["S3" if sc_ == "S3b" else sc_]
    yv, Sv, Rv = scores_for(sfun, D_VAL, rep, kind, n, gal=gal); yt, St, Rt = scores_for(sfun, tds, rep, kind, n, gal=gal); VAL[sc_] = (yv, Sv, Rv, yt, St, Rt)
    for far in [0.01, 0.001]:
        cal, nj, delta = calibrate(yv, Sv, far)
        CALS.append(dict(scenario=name, target_FAR=f"{far*100:g} %", global_tau=cal["G"][0][0], delta=delta,
                         median_val_impostor_claims_per_target=int(np.median(nj)), resolvable_targets=int((np.floor(far * nj) >= 1).sum()),
                         T2_weight_median=float(np.median(nj / (nj + 1 / far)))))
        for k_, (tau, dl) in cal.items():
            met, pt, an, at = evaluate(yt, St, Rt, tau, dl)
            ROWS.append(dict(scenario=name, target_FAR=f"{far*100:g} %", system=SYS[k_], **met)); PT[(sc_, far, k_)] = pt; PAIRS[(sc_, far, k_)] = (an, at)
        g_ = [r for r in ROWS if r["scenario"] == name and r["target_FAR"] == f"{far*100:g} %" and r["system"] == SYS["G"]][0]; ref = A1_REF.get((sc_, far))
        if ref: print(f"baseline check {name}, {far*100:g} % FAR: GAR {g_['GAR']:.3f} (A1 {ref[0]}), FAR {g_['FAR']:.3f} (A1 {ref[1]}), "
                      f"worst pair {g_['worst_pair_FAR']:.3f} (A1 {ref[2]}) -> {'REPRODUCED' if np.allclose([g_['GAR'], g_['FAR'], g_['worst_pair_FAR']], ref, atol=0.01) else 'DIFFERS - check'}")

print("\n=== A6 CALIBRATION (38 ft validation only) ===")
print(pd.DataFrame(CALS).set_index(["scenario", "target_FAR"]).round(4).to_string())
print("resolvable_targets = targets whose own validation impostor claims can resolve the FAR target (>= 1 claim above the threshold).")

# ---------------- STEP 2: difficult pairs on VALIDATION (used for nothing but this diagnosis) ----------------
yv, Sv, Rv, yt, St, Rt = VAL["S3"]; tg1 = calibrate(yv, Sv, 0.01)[0]["G"][0][0]
def pair_auc(gen, imp): return roc_auc_score(np.r_[np.ones(len(gen)), np.zeros(len(imp))], np.r_[gen, imp]) * 100 if len(gen) and len(imp) else np.nan
TG = []
for j in range(len(SER)):
    gj = Sv[yv == j, j]; Ij = Sv[yv != j, j]
    if not len(gj): continue
    att_max = {a: Sv[yv == a, j].max() for a in np.unique(yv) if a != j}; a_ = max(att_max, key=att_max.get)
    TG.append(dict(target=SER[j], genuine_decisions=len(gj), genuine_recordings=len(set(Rv[yv == j])), impostor_decisions=len(Ij),
                   impostor_recordings=len(set(Rv[yv != j])), genuine_min=gj.min(), genuine_p5=np.percentile(gj, 5), impostor_max=Ij.max(),
                   overlap=bool(Ij.max() >= gj.min()), val_impostor_accepted_at_G1pct=int((Ij >= tg1).sum()), strongest_attacker=SER[a_],
                   its_decisions=int((yv == a_).sum()), its_recordings=len(set(Rv[yv == a_])), its_max=att_max[a_], target_AUC=pair_auc(gj, Ij)))
TG = pd.DataFrame(TG).set_index("target").sort_values("impostor_max", ascending=False)
print("\n=== STEP 2. S3 VALIDATION (38 ft): genuine vs impostor scores of every CLAIMED identity (most impersonable first) ===")
print(TG.round(4).to_string())
# pairs: the 10 strongest on validation + every pair accepted on test by the global rule (test used ONLY to describe, never to select)
an, at = PAIRS[("S3", 0.01, "G")]; test_pairs = {(a, c) for a, c in np.argwhere(an > 0) if a != c}
val_rank = sorted([(Sv[yv == a, c].max(), a, c) for a in np.unique(yv) for c in range(len(SER)) if a != c], reverse=True)[:10]
PL = []
for a, c in sorted({(a, c) for _, a, c in val_rank} | test_pairs):
    PL.append(dict(pair=f"{SER[a]} as {SER[c]}", source=("val top-10" if (a, c) in {(a_, c_) for _, a_, c_ in val_rank} else "") +
                   (" + test-accepted" if (a, c) in test_pairs else ""),
                   val_attempts=int((yv == a).sum()), val_recordings=len(set(Rv[yv == a])), val_attacker_max=Sv[yv == a, c].max(),
                   val_target_genuine_min=Sv[yv == c, c].min() if (yv == c).any() else np.nan, val_AUC_genuine_vs_attacker=pair_auc(Sv[yv == c, c], Sv[yv == a, c]),
                   test_attempts=int((yt == a).sum()), test_recordings=len(set(Rt[yt == a])), test_AUC_genuine_vs_attacker=pair_auc(St[yt == c, c], St[yt == a, c])))
PL = pd.DataFrame(PL).set_index("pair").sort_values("val_attacker_max", ascending=False)
print("\n=== STEP 2. DIFFICULT PAIRS — are the attacker's scores for the target distinguishable from the target's own? (AUC 100 = fully separable, 50 = identical) ===")
print(PL.round(4).to_string())

# ---------------- STEP 5: results ----------------
RES6 = pd.DataFrame(ROWS).set_index(["scenario", "target_FAR", "system"])
print("\n=== A6. TEST RESULTS — identical test decisions for every system; thresholds from 38 ft (%) ===")
print(RES6.round(3).to_string())
for far in [0.01, 0.001]:
    P_ = pd.DataFrame({SYS[k_]: PT[("S3", far, k_)] for k_ in SYS}).round(1)
    print(f"\n=== PER-TARGET GAR, S3 test, {far*100:g} % FAR (%) ===\n" + P_.to_string())
    allp = set()
    for k_ in SYS:
        an, at = PAIRS[("S3", far, k_)]; allp |= {(a, c) for a, c in np.argwhere(an > 0) if a != c}
    if allp:
        T_ = pd.DataFrame({SYS[k_]: {f"{SER[a]} as {SER[c]}": f"{PAIRS[('S3', far, k_)][0][a, c]}/{PAIRS[('S3', far, k_)][1][a]}" for a, c in sorted(allp)} for k_ in SYS})
        print(f"\n=== EVERY ATTACKER-TARGET PAIR ACCEPTED AT LEAST ONCE BY ANY SYSTEM, S3 test, {far*100:g} % FAR (accepted / attempts) ===\n" + T_.to_string())
RES6.to_csv(os.path.join(WORK, "auth_A6_results.csv")); TG.to_csv(os.path.join(WORK, "auth_A6_val_targets.csv")); PL.to_csv(os.path.join(WORK, "auth_A6_pairs.csv"))
