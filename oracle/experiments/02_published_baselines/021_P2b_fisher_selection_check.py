"""P2b CHECK: is Fisher feature selection better than the baseline at EVERY genuine-acceptance level? (run after P0 and P2)

Stage P2b of the ORACLE authentication pipeline (stage 21 of 82 in run order).
Source: notebook cell(s) 31. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===== P2b CHECK: is Fisher feature selection better than the baseline at EVERY genuine-acceptance level? (run after P0 and P2) =====
# Both systems get thresholds (from 38 ft only) that accept the same share of genuine validation attempts; 5 levels, S3 and S2.
# P2b counts as a real improvement only if, at EVERY level, its test FAR is lower with a 95 % CI below 0 and its GAR is not lower.
nmP = "P2b feature selection, Fisher J"; rows_c = []
for sc_ in ["S3", "S2"]:
    yvB, SvB, _ = scores_m(BASE, sc_, D_VAL); yvP, SvP, _ = scores_m(METHODS[nmP], sc_, D_VAL)
    yt, StB, Rt = scores_m(BASE, sc_, D_TEST); _, StP, RtP = scores_m(METHODS[nmP], sc_, D_TEST); assert (Rt == RtP).all()
    i = np.arange(len(yt)); mk = np.ones_like(StB, bool); mk[i, yt] = False; codes, uniq = pd.factorize(Rt)
    Bi = np.random.default_rng(0).integers(0, len(uniq), (4000, len(uniq)))
    def rr(A_):
        g = np.bincount(codes, A_[i, yt].astype(float)); gn = np.bincount(codes); f = np.bincount(codes, (A_ & mk).sum(1)); fn = np.bincount(codes, mk.sum(1))
        return g[Bi].sum(1) / gn[Bi].sum(1) * 100, f[Bi].sum(1) / fn[Bi].sum(1) * 100
    for g in [100, 97.9, 95.8, 93.8, 91.7]:
        AB, AP = StB >= global_at_gar(yvB, SvB, g), StP >= global_at_gar(yvP, SvP, g)
        (gb, fb), (gp, fp) = rr(AB), rr(AP); dF, dG = fp - fb, gp - gb
        rows_c.append(dict(scenario=sc_, val_GAR_level=g, baseline_GAR=AB[i, yt].mean() * 100, P2b_GAR=AP[i, yt].mean() * 100,
                           baseline_FAR=AB[mk].mean() * 100, P2b_FAR=AP[mk].mean() * 100,
                           FAR_difference_CI=f"{np.percentile(dF, 2.5):+.3f} to {np.percentile(dF, 97.5):+.3f}",
                           P2b_better=bool(np.percentile(dF, 97.5) < 0 and np.percentile(dG, 2.5) > -1.0)))
CK = pd.DataFrame(rows_c).set_index(["scenario", "val_GAR_level"])
print("=== P2b vs baseline at 5 matched genuine-acceptance levels (test, %) ===")
print(CK.round(3).to_string())
print(f"\nP2b better at {int(CK.P2b_better.sum())} of {len(CK)} levels ->",
      "REAL IMPROVEMENT (consistent)" if CK.P2b_better.all() else "NOT consistent: report as a minor observation, not a contribution")
