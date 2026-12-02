"""Did the filter remove the distance? Stability (ICC) of every trait across recordings

Stage icc of the ORACLE authentication pipeline (stage 4 of 82 in run order).
Source: notebook cell(s) 7. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
KEYS = [k for k in FF if OK(k)]
def icc_table(fs, names):
    rows = []
    for j, nm in enumerate(names):
        per = [np.array([np.median(FF[k][fs][:, j]) for k in KEYS if k[0] == s]) for s in SER]
        allv = np.concatenate(per); gm = allv.mean()
        b = np.mean([(v.mean() - gm) ** 2 for v in per]); w = np.mean([v.var() for v in per])
        rows.append(dict(feature=nm, ICC=b / (b + w + 1e-30)))
    return pd.DataFrame(rows).set_index("feature")
ICC_CF = icc_table("cf", CF_NAMES).sort_values("ICC", ascending=False)
RAW_NAMES = ["dc", "iq_improper"] + [f"lag{k}_{p}" for k in [1, 2, 4, 8, 16, 32, 64] for p in ("re", "im")]
ICC_RAW = icc_table("raw", RAW_NAMES); ICC_H = icc_table("hshape", [f"|H({k})|" for k in USED])
ICC_CF2 = icc_table("cf2", CF2_NAMES).sort_values("ICC", ascending=False)
print("AFTER the filter, v2 features:\n" + ICC_CF2.round(3).to_string())
print("\nAFTER the filter, v1 features (previous notebook):\n" + ICC_CF.round(3).to_string())
print(f"\nBEFORE the filter (raw burst features): median ICC {ICC_RAW.ICC.median():.3f}, max {ICC_RAW.ICC.max():.3f} ({ICC_RAW.ICC.idxmax()})")
print(f"Channel shape |H(k)| (what the filter removed): median ICC {ICC_H.ICC.median():.3f}  (low = it belongs to the place, not the radio)")
ICC_CF.to_csv(os.path.join(WORK, "icc_v1.csv")); ICC_CF2.to_csv(os.path.join(WORK, "icc_v2.csv"))
