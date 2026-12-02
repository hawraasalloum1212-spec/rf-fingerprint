"""A2. ALL ATTACKER-TARGET PAIRS AT EVERY DISTANCE

Stage A2 of the ORACLE authentication pipeline (stage 8 of 82 in run order).
Source: notebook cell(s) 15. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== A2. ALL ATTACKER-TARGET PAIRS AT EVERY DISTANCE =====================
import warnings; warnings.filterwarnings("ignore", message="All-NaN slice")
if "thr_for_far" not in globals():
    def thr_for_far(imp, far):
        s = np.sort(imp)[::-1]; k = int(np.floor(far * len(s))); return np.nextafter(s[k], np.inf) if k < len(s) else -np.inf
rep3, kind3, n3 = CHOSEN["S3"]; GAL62 = [d for d in D_GAL if d != 62]
PAIR_THR = {"EER point": None, "FAR 1 %": 0.01, "FAR 0.1 %": 0.001}
DIST_RUNS = [(38, D_GAL)] + [(d, D_GAL) for d in D_TEST] + [(62, GAL62)]      # (probe distance, enrolled distances)
_tau = {}
def taus_for(gal):
    if tuple(gal) not in _tau:
        yv, Sv, _ = scores_for("S3", D_VAL, rep3, kind3, n3, gal=gal); _, iv, _ = split(yv, Sv)
        _tau[tuple(gal)] = {nm: (eer_tau(yv, Sv) if f is None else thr_for_far(iv, f)) for nm, f in PAIR_THR.items()}
    return _tau[tuple(gal)]
pname = lambda t, c: f"{SER[t]} as {SER[c]}"
MEAN, ACC, NDEC, SUMM = {}, {}, {}, []
for d, gal in DIST_RUNS:
    y, S, _ = scores_for("S3", [d], rep3, kind3, n3, gal=gal); tau = taus_for(gal)
    M = np.full((len(SER), len(SER)), np.nan); Nd = np.zeros((len(SER), len(SER)), int); A = {nm: np.full_like(M, np.nan) for nm in PAIR_THR}
    for t in np.unique(y):
        r_ = S[y == t]
        for c in range(len(SER)):
            if c == t: continue
            M[t, c] = r_[:, c].mean(); Nd[t, c] = len(r_)
            for nm in PAIR_THR: A[nm][t, c] = (r_[:, c] >= tau[nm]).mean()
    MEAN[d], ACC[d], NDEC[d] = M, A, Nd
    g, i, tw = split(y, S); ts, tc = np.unravel_index(np.nanargmax(M), M.shape); ta, ca = np.unravel_index(np.nanargmax(A["FAR 1 %"]), M.shape)
    SUMM.append(dict(distance=f"{d} ft" + (" (validation)" if d == 38 else " (never enrolled)"),
                     GAR_1pct=(g >= tau["FAR 1 %"]).mean() * 100, FAR_1pct=(i >= tau["FAR 1 %"]).mean() * 100,
                     strongest_by_score=pname(ts, tc), worst_pair_1pct=(pname(ta, ca) if np.nanmax(A["FAR 1 %"]) > 0 else "none accepted"),
                     worst_pair_acc_1pct=np.nanmax(A["FAR 1 %"]) * 100, pairs_accepted_1pct=int((A["FAR 1 %"] > 0).sum()),
                     pairs_accepted_EER=int((A["EER point"] > 0).sum()), decisions_per_pair=int(np.median(Nd[Nd > 0]))))
SUMM = pd.DataFrame(SUMM).set_index("distance")
print("=== (1) PER-DISTANCE SUMMARY — thresholds from 38 ft (%; 'strongest_by_score' = highest mean claim score) ===")
print(SUMM.round(2).to_string())

# ---- (2) is the attacker ranking at 38 ft the ranking everywhere? ----
from scipy.stats import spearmanr
off = ~np.eye(len(SER), dtype=bool); ref = MEAN[38][off]; top10 = lambda M: set(np.argsort(-np.nan_to_num(M[off], nan=-1))[:10])
s38 = np.unravel_index(np.nanargmax(MEAN[38]), MEAN[38].shape); STAB = []
for d, _ in DIST_RUNS[1:]:
    ok = ~np.isnan(ref) & ~np.isnan(MEAN[d][off])
    STAB.append(dict(distance=f"{d} ft", spearman_with_38ft=spearmanr(ref[ok], MEAN[d][off][ok]).correlation,
                     top10_shared_with_38ft=len(top10(MEAN[38]) & top10(MEAN[d])),
                     strongest_here=pname(*np.unravel_index(np.nanargmax(MEAN[d]), MEAN[d].shape)),
                     same_as_38ft=np.unravel_index(np.nanargmax(MEAN[d]), MEAN[d].shape) == s38,
                     acc_1pct_of_38ft_strongest=ACC[d]["FAR 1 %"][s38] * 100, acc_1pct_of_strongest_here=np.nanmax(ACC[d]["FAR 1 %"]) * 100))
STAB = pd.DataFrame(STAB).set_index("distance")
print(f"\n=== (2) DOES THE 38 ft STRONGEST ATTACKER ({pname(*s38)}) STAY THE STRONGEST? ===")
print("spearman = agreement of the 240-pair ranking with 38 ft (1 = same order); top10_shared = how many of the 10 most dangerous pairs are the same")
print(STAB.round(2).to_string())

# ---- (3) acceptance of every dangerous pair at every distance ----
dang = set()
for d, _ in DIST_RUNS:
    o = np.argsort(-np.nan_to_num(MEAN[d], nan=-1), axis=None)[:5]; dang |= {tuple(np.unravel_index(j, MEAN[d].shape)) for j in o}
    dang |= {tuple(ix) for ix in np.argwhere(np.nan_to_num(ACC[d]["FAR 1 %"]) > 0)}
TABP = pd.DataFrame({f"{d} ft": {pname(t, c): ACC[d]["FAR 1 %"][t, c] * 100 for t, c in dang} for d, _ in DIST_RUNS})
TABP["worst test distance"] = TABP.drop(columns="38 ft").idxmax(1); TABP["worst over test distances"] = TABP.drop(columns=["38 ft", "worst test distance"]).max(1)
TABP = TABP.sort_values("worst over test distances", ascending=False)
print("\n=== (3) ACCEPTANCE (%) AT THE 1 % FAR THRESHOLD — every pair that is top-5 by score or accepted at least once at ANY distance ===")
print(TABP.head(30).round(1).to_string())
print(f"... {len(TABP)} pairs listed in total (CSV has all)")

# ---- (4) worst case over distances, all 240 pairs ----
for nm in PAIR_THR:
    W = np.nanmax(np.stack([ACC[d][nm] for d, _ in DIST_RUNS[1:]]), 0)[off] * 100
    W38 = ACC[38][nm][off] * 100
    print(f"\n(4) {nm}: pairs ever accepted at a test distance: {int((W > 0).sum())} of 240 (at 38 ft only: {int((W38 > 0).sum())}) | "
          f"> 10 %: {int((W > 10).sum())} | > 25 %: {int((W > 25).sum())} | > 50 %: {int((W > 50).sum())}")
W1 = np.nanmax(np.stack([ACC[d]["FAR 1 %"] for d in D_TEST]), 0)[off] * 100
print(f"    (same, 1 % FAR, test distances 8-56 ft only, without 62 ft: {int((W1 > 0).sum())} pairs ever accepted, {int((W1 > 10).sum())} above 10 %)")

# ---- (5) most dangerous attacker of every claimed radio at every distance ----
MD = pd.DataFrame({f"{d} ft": {SER[c]: SER[int(np.nanargmax(MEAN[d][:, c]))] for c in range(len(SER))} for d, _ in DIST_RUNS})
MD["different attackers"] = MD.nunique(1)
print("\n=== (5) MOST DANGEROUS ATTACKER (highest mean claim score) OF EVERY CLAIMED RADIO, PER DISTANCE ===")
print(MD.to_string())
print(f"claimed radios whose most dangerous attacker changes with distance: {int((MD['different attackers'] > 1).sum())} of {len(SER)}")

# ---- (6) heatmaps ----
fig, ax = plt.subplots(1, len(DIST_RUNS), figsize=(3.2 * len(DIST_RUNS), 3.4))
for a, (d, _) in zip(ax, DIST_RUNS):
    im = a.imshow(ACC[d]["FAR 1 %"] * 100, vmin=0, vmax=50, cmap="Reds"); a.set_title(f"{d} ft"); a.set_xticks([]); a.set_yticks([])
ax[0].set_ylabel("attacker radio"); ax[len(ax) // 2].set_xlabel("claimed radio"); fig.colorbar(im, ax=ax, fraction=0.012, label="accepted (%)")
fig.suptitle("Impostor acceptance of every attacker-target pair at the 1 % FAR threshold (set on 38 ft)"); plt.show()
print(f"resolution: ~{int(np.median(NDEC[38][NDEC[38] > 0]))} decisions per pair per distance -> one accepted decision = "
      f"{100 / max(1, int(np.median(NDEC[38][NDEC[38] > 0]))):.0f} points. Use the mean claim score ranking for comparisons; acceptance shows the actual risk.")
SUMM.to_csv(os.path.join(WORK, "auth_pairs_summary.csv")); STAB.to_csv(os.path.join(WORK, "auth_pairs_stability.csv"))
TABP.to_csv(os.path.join(WORK, "auth_pairs_per_distance.csv")); MD.to_csv(os.path.join(WORK, "auth_most_dangerous_attacker.csv"))
