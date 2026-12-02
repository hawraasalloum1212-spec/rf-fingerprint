"""P1. PAPER 1 (distance-invariant RFF) — DIAGNOSIS: which traits change with distance?

Stage P1 of the ORACLE authentication pipeline (stage 19 of 82 in run order).
Source: notebook cell(s) 29. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== P1. PAPER 1 (distance-invariant RFF) — DIAGNOSIS: which traits change with distance? =====================
# Uses ONLY the gallery distances (2, 14, 26, 50, 62 ft) to measure separability and stability; 8 / 38 / 62 ft shifts are
# shown for description only (nothing is selected from them).  Units: per-recording mean of each standardized trait.
#   between = variance of the radio means; within_dist = variance of a radio's recordings ACROSS distances (both runs);
#   within_pkt = variance of n-packet group means inside one recording (measurement noise at the decision size).
#   Fisher J = between / within_pkt ;  J_robust = between / (within_dist + within_pkt)  (higher = separates radios AND stays put)
rep, _, n3 = cfg("S3")
def rec_means(ds): return {k: arr(k, rep).mean(0) for k in keys(ds)}
RM = rec_means(D_GAL); mu_all = np.mean(list(RM.values()), 0); sd_all = np.std(list(RM.values()), 0) + 1e-12
Zr = {k: (v - mu_all) / sd_all for k, v in RM.items()}
radio_mean = np.stack([np.mean([Zr[k] for k in Zr if k[0] == s], 0) for s in SER])
between = radio_mean.var(0)
within_dist = np.mean([np.var([Zr[k] for k in Zr if k[0] == s], 0) for s in SER], 0)
within_pkt = np.mean([grp_arr((arr(k, rep) - mu_all) / sd_all, n3).var(0) for k in keys(D_GAL) if len(grp_arr(arr(k, rep), n3)) > 1], 0)
FEAT = pd.DataFrame(dict(between=between, within_dist=within_dist, within_pkt=within_pkt, Fisher_J=between / (within_pkt + 1e-12),
                         J_robust=between / (within_dist + within_pkt + 1e-12)), index=NAMES)
FEAT["ICC_like"] = FEAT.between / (FEAT.between + FEAT.within_dist)
print("=== P1. SEPARABILITY vs DISTANCE-STABILITY of every trait (gallery distances only) ===")
print(FEAT.sort_values("J_robust", ascending=False).round(4).to_string())
# shift of each trait at 8 / 38 / 62 ft from the radio's own gallery mean, in units of the between-radio spread (description only)
sb = np.sqrt(between) + 1e-12; SH = {}
for d in [8, 38, 56, 62]:
    sh = [np.abs(((arr(k, rep).mean(0) - mu_all) / sd_all - radio_mean[S2I[k[0]]]) / sb) for k in keys([d])]
    SH[f"{d} ft"] = np.median(sh, 0)
SHT = pd.DataFrame(SH, index=NAMES)
lab = lambda v: "stable" if v < 0.5 else ("moderate" if v < 1 else "UNSTABLE")
print("\n=== P1. SHIFT FROM THE RADIO'S OWN GALLERY MEAN (median over recordings; 1.0 = typical gap between two radios). "
      "Rule fixed in advance: < 0.5 stable, 0.5-1 moderate, > 1 UNSTABLE ===")
print(pd.concat([SHT.round(2), SHT.apply(lambda c: c.map(lab)).add_suffix(" verdict")], axis=1).to_string())
# which traits separate the most confusable pairs?  pairs chosen on 38 ft VALIDATION from the baseline scores
yv, Sv, _ = scores_m(BASE, "S3", D_VAL)
VPAIRS = sorted([(Sv[yv == a, c].max(), a, c) for a in np.unique(yv) for c in range(len(SER)) if a != c], reverse=True)[:6]
wsd = np.sqrt(within_dist + within_pkt) + 1e-12
PS = pd.DataFrame({f"{SER[a]} vs {SER[c]}": np.abs(radio_mean[a] - radio_mean[c]) / wsd for _, a, c in VPAIRS}, index=NAMES)
print("\n=== P1. SEPARATION OF THE 6 MOST CONFUSABLE PAIRS (chosen on 38 ft validation), per trait: |mean difference| / within-radio spread "
      "(> 2 = this trait separates the pair well) ===")
print(PS.round(2).to_string())
FEAT.to_csv(os.path.join(WORK, "P1_feature_stability.csv")); SHT.to_csv(os.path.join(WORK, "P1_shift_by_distance.csv")); PS.to_csv(os.path.join(WORK, "P1_pair_separation.csv"))
