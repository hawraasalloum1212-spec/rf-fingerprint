"""OPERATING POINTS: FRR, FAR targets (1 %, 0.1 %, 0.01 %), worst attacker pair

Stage A1 of the ORACLE authentication pipeline (stage 7 of 82 in run order).
Source: notebook cell(s) 13. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== OPERATING POINTS: FRR, FAR targets (1 %, 0.1 %, 0.01 %), worst attacker pair =====================
# Paste as ONE new cell at the END of ORACLE_Final_Paper (after section 5). Uses the configuration chosen in section 5.
# * Every threshold is fixed on the 38 ft VALIDATION scores, then applied unchanged to the test distances.
# * FRR = 1 - GAR at that fixed threshold (your own device refused).
# * "test EER" is descriptive only: it is computed from the TEST score distribution, so it is not the error of a
#   deployed system; the deployed error is FAR / FRR at the validation-fixed threshold.
# * worst pair: for every (attacker radio, claimed radio) pair, the share of the attacker's decisions accepted as the
#   claimed radio. The maximum over all 240 pairs is the strongest attacker against the complete classifier.
#   "val-strongest pair": the attacker chosen on VALIDATION (highest mean claimed-radio score), evaluated on test,
#   i.e. what an attacker who studied the system beforehand would pick.
def thr_for_far(imp, far):
    """highest-score impostors accepted <= far (strictly above the k-th highest impostor score)"""
    s = np.sort(imp)[::-1]; k = int(np.floor(far * len(s)))
    return np.nextafter(s[k], np.inf) if k < len(s) else -np.inf

def pair_far(y, S, tau):
    M = np.full((len(SER), len(SER)), np.nan); N = np.zeros((len(SER), len(SER)), int)
    for t in np.unique(y):
        rows = S[y == t]
        for c in range(len(SER)):
            if c != t: M[t, c] = (rows[:, c] >= tau).mean(); N[t, c] = len(rows)
    return M, N

def strongest_on_val(y, S):
    M = np.full((len(SER), len(SER)), -np.inf)
    for t in np.unique(y):
        for c in range(len(SER)):
            if c != t: M[t, c] = S[y == t, c].mean()
    return np.unravel_index(np.nanargmax(M), M.shape)

def roc_eer(g, i):
    fpr, tpr, _ = roc_curve(np.r_[np.ones(len(g)), np.zeros(len(i))], np.r_[g, i]); j = np.nanargmin(np.abs(fpr - (1 - tpr)))
    return (fpr[j] + 1 - tpr[j]) / 2

runs = [(f"{sc_} {SCEN[sc_]}", sc_, CHOSEN[sc_], D_GAL, D_TEST) for sc_ in ["S1", "S2", "S3"]]
runs.append(("S3b 62 ft, never enrolled", "S3", CHOSEN["S3"], [d for d in D_GAL if d != 62], [62]))
OP, WORST = [], []
for name, sc_, (rep, kind, n), gal, test_d in runs:
    yv, Sv, _ = scores_for(sc_, D_VAL, rep, kind, n, gal=gal); yt, St, Rt = scores_for(sc_, test_d, rep, kind, n, gal=gal)
    gv, iv, _ = split(yv, Sv); g, i, tw = split(yt, St)
    at, ac = strongest_on_val(yv, Sv)
    for rule, tau in [("validation EER point", eer_tau(yv, Sv))] + [(f"validation FAR = {f*100:g} %", thr_for_far(iv, f)) for f in (0.01, 0.001, 0.0001)]:
        M, N = pair_far(yt, St, tau); t_, c_ = np.unravel_index(np.nanargmax(M), M.shape)
        resolvable = ("yes" if rule.endswith("point") or len(iv) * float(rule.split("=")[1].strip(" %")) / 100 >= 1 else
                      f"NO (needs >= {int(100 / float(rule.split('=')[1].strip(' %')))} validation impostor trials, has {len(iv)})")
        OP.append(dict(scenario=name, threshold=rule, val_FAR=(iv >= tau).mean() * 100, GAR=(g >= tau).mean() * 100,
                       FRR=(g < tau).mean() * 100, FAR=(i >= tau).mean() * 100, FAR_twin=(tw >= tau).mean() * 100,
                       FAR_worst_pair=np.nanmax(M) * 100, worst_pair=(f"{SER[t_]} as {SER[c_]}" if np.nanmax(M) > 0 else "none accepted"),
                       pairs_with_any_acceptance=f"{int((M > 0).sum())} of {int((N > 0).sum())}", FAR_val_strongest_pair=M[at, ac] * 100,
                       val_strongest_pair=f"{SER[at]} as {SER[ac]}", test_impostor_trials=len(i), target_resolvable_on_val=resolvable))
    WORST.append(dict(scenario=name, test_EER_descriptive=roc_eer(g, i) * 100, decisions_per_pair=int(np.median(N[N > 0]))))
OP = pd.DataFrame(OP).set_index(["scenario", "threshold"])
num = [c for c in OP.columns if OP[c].dtype.kind == "f"]
pd.set_option("display.max_colwidth", 60)
print("=== OPERATING POINTS — thresholds fixed on 38 ft, results on TEST (%) ===")
print(OP[["val_FAR", "GAR", "FRR", "FAR", "FAR_twin", "FAR_worst_pair", "worst_pair", "pairs_with_any_acceptance"]].round(3).to_string())
print("\n--- strongest attacker chosen on validation, and whether each FAR target can be set from 38 ft ---")
print(OP[["FAR_val_strongest_pair", "val_strongest_pair", "test_impostor_trials", "target_resolvable_on_val"]].round(3).to_string())
W = pd.DataFrame(WORST).set_index("scenario")
print("\n--- descriptive only (computed on the TEST scores, not a deployed error rate) ---\n" + W.round(3).to_string())
print("\nresolution: pooled FAR on test = accepted / test_impostor_trials (smallest non-zero value = 100/N %);"
      " a per-pair FAR uses only ~decisions_per_pair trials, so one accepted decision = 100/decisions_per_pair %.")
OP.to_csv(os.path.join(WORK, "operating_points.csv")); W.to_csv(os.path.join(WORK, "test_eer_descriptive.csv"))
