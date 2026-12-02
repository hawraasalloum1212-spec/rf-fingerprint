"""both_splits_summary

Stage E9s of the ORACLE authentication pipeline (stage 47 of 82 in run order).
Source: notebook cell(s) 62. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
for nm, f in [("paper split", os.path.join(WORK, "E9_curves.csv")), ("confirmation split", os.path.join(WORK, "split2", "E9_curves.csv"))]:
    d = pd.read_csv(f); d = d[d.gate.isin(["99 %", "no gate"])].copy()
    tw = d.attacker.isin(["3123D58", "3123D79"])                                   # remove the twin claim from these two attackers' 15 claims
    d["unknown_FAR_no_twins"] = np.where(tw, (15 * d.unknown_FAR - d.twin.fillna(0)) / 14, d.unknown_FAR)
    t = d.groupby(["packets", "gate", "method"], sort=False).agg(known_GAR=("known_GAR", "mean"), unknown_FAR=("unknown_FAR", "mean"),
                                                                 unknown_FAR_no_twins=("unknown_FAR_no_twins", "mean"), twins=("twin", "mean"))
    print(f"=== {nm} — operating points (no gate, and gate 99 %) ==="); print(t.round(2).to_string()); print()
