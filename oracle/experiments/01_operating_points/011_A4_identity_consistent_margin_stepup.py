"""A4. IDENTITY-CONSISTENT VERIFICATION + MARGIN + STEP-UP

Stage A4 of the ORACLE authentication pipeline (stage 11 of 82 in run order).
Source: notebook cell(s) 21. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== A4. IDENTITY-CONSISTENT VERIFICATION + MARGIN + STEP-UP =====================
import warnings; warnings.filterwarnings("ignore", message="All-NaN slice")
if "thr_for_far" not in globals():
    def thr_for_far(imp, far):
        s = np.sort(imp)[::-1]; k = int(np.floor(far * len(s))); return np.nextafter(s[k], np.inf) if k < len(s) else -np.inf
rep3, kind3, n3 = CHOSEN["S3"]; GAL62 = [d for d in D_GAL if d != 62]; n3b = 2 * n3; GEN_LOSS = 0.02
DIST_RUNS = [(38, D_GAL)] + [(d, D_GAL) for d in D_TEST] + [(62, GAL62)]
def top2(S): s = np.sort(S, 1); return S.argmax(1), s[:, -1] - s[:, -2]
_cal = {}
def calib(gal, n):
    """tau (1 % FAR) and delta (<= 2 % genuine below it) from the 38 ft validation recordings"""
    if (tuple(gal), n) not in _cal:
        yv, Sv, _ = scores_for("S3", D_VAL, rep3, kind3, n, gal=gal); _, iv, _ = split(yv, Sv); tau = thr_for_far(iv, 0.01)
        top, m = top2(Sv); ok = (top == yv) & (Sv[np.arange(len(yv)), yv] >= tau)
        _cal[(tuple(gal), n)] = (tau, float(np.quantile(m[ok], GEN_LOSS)) if ok.any() else 0.0)
    return _cal[(tuple(gal), n)]
def rules(y, S, R, Sb, Rb, gal):
    tau, dl = calib(gal, n3); taub, dlb = calib(gal, n3b); top, m = top2(S); C = np.arange(len(SER))[None, :]
    R0 = S >= tau; R1 = R0 & (top[:, None] == C); R2 = R1 & (m[:, None] >= dl)
    # step-up: decision j of a recording -> 2n decision j // 2 of the same recording
    j = pd.Series(R).groupby(R).cumcount().values; posb = {(r, i): p for p, (r, i) in enumerate(zip(Rb, pd.Series(Rb).groupby(Rb).cumcount().values))}
    R3 = R2.copy(); unsure = R1 & ~R2; need = unsure.any(1)
    if len(Sb):
        topb, mb = top2(Sb); okb = (Sb >= taub) & (topb[:, None] == C) & (mb[:, None] >= dlb)
        for i in np.where(need)[0]:
            p = posb.get((R[i], j[i] // 2))
            if p is not None: R3[i] = R3[i] | (unsure[i] & okb[p])
    return {"R0 score >= tau": R0, "R1 + best match": R1, "R2 + margin": R2, "R3 + margin + step-up": R3}, need.mean() * 100, (tau, dl)
def measure(y, A):
    g = A[np.arange(len(y)), y]; mk = np.ones_like(A, bool); mk[np.arange(len(y)), y] = False
    M = np.full((len(SER), len(SER)), np.nan)
    for t in np.unique(y):
        for c in range(len(SER)):
            if c != t: M[t, c] = A[y == t, c].mean()
    w = np.unravel_index(np.nanargmax(M), M.shape)
    return dict(GAR=g.mean() * 100, FAR=A[mk].mean() * 100, worst_pair=np.nanmax(M) * 100,
                worst=(f"{SER[w[0]]} as {SER[w[1]]}" if np.nanmax(M) > 0 else "none"), pairs_accepted=int((M > 0).sum())), M
rowsA4, PM = [], {}
for d, gal in DIST_RUNS:
    y, S, R = scores_for("S3", [d], rep3, kind3, n3, gal=gal); _, Sb, Rb = scores_for("S3", [d], rep3, kind3, n3b, gal=gal)
    RU, need, (tau, dl) = rules(y, S, R, Sb, Rb, gal)
    for rn, A in RU.items():
        met, M = measure(y, A); PM[(d, rn)] = M
        rowsA4.append(dict(distance=f"{d} ft" + (" (val)" if d == 38 else ""), rule=rn, **met, step_up_needed=(need if rn.startswith("R3") else np.nan)))
A4T = pd.DataFrame(rowsA4).set_index(["distance", "rule"])
print(f"=== A4. VERIFICATION RULES PER DISTANCE — tau = 1 % FAR on 38 ft, delta = <= {GEN_LOSS*100:.0f} % genuine 38 ft decisions below it; {n3} packets (step-up: {n3b}) ===")
print(A4T.round(2).to_string())
print("\n=== A4. SUMMARY OVER THE NEVER-ENROLLED TEST DISTANCES 8-56 ft (mean of distances) and 62 ft ===")
sub = A4T.reset_index(); sub["group"] = np.where(sub.distance.str.startswith("62"), "62 ft", np.where(sub.distance.str.contains("val"), "38 ft (val)", "8-56 ft"))
print(sub.groupby(["group", "rule"])[["GAR", "FAR", "worst_pair", "pairs_accepted"]].agg(["mean", "max"]).round(2).to_string())
# the dangerous pairs from A2, under every rule (acceptance %, worst over 8-56 ft and at 62 ft)
dp = sorted({(t, c) for d, _ in DIST_RUNS for t, c in np.argwhere(np.nan_to_num(PM[(d, "R0 score >= tau")]) > 0)},
            key=lambda tc: -max(np.nan_to_num(PM[(d, "R0 score >= tau")][tc]) for d, _ in DIST_RUNS))
TP = pd.DataFrame({rn: {f"{SER[t]} as {SER[c]}": f"{max(np.nan_to_num(PM[(d, rn)][t, c]) for d in D_TEST) * 100:.0f} | {np.nan_to_num(PM[(62, rn)][t, c]) * 100:.0f}"
                        for t, c in dp[:20]} for rn in ["R0 score >= tau", "R1 + best match", "R2 + margin", "R3 + margin + step-up"]})
print("\n=== A4. THE MOST DANGEROUS PAIRS UNDER EACH RULE — 'worst over 8-56 ft | 62 ft' acceptance (%) ===")
print(TP.to_string())
print(f"\nresolution: ~{len(y) // max(1, len(np.unique(y)))} decisions per radio per distance, so one accepted decision of a pair = {100 / max(1, len(y) // max(1, len(np.unique(y)))):.0f} points.")
A4T.to_csv(os.path.join(WORK, "auth_A4_rules.csv")); TP.to_csv(os.path.join(WORK, "auth_A4_dangerous_pairs.csv"))
