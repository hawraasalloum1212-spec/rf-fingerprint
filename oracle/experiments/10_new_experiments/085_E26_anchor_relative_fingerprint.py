"""E26. "Project everything against one device": an anchor-relative fingerprint, alone and with drift transfer

Idea (device charting / reference-device methods): a known ANCHOR radio transmits from the same place as the device,
and its live fingerprint is subtracted from every window: r = x - x_anchor(same distance). Whatever the place does to
BOTH radios cancels; what is left is how the device differs from the anchor. Assumption, stated: the anchor is heard at
the same distance as the device (true in ORACLE, where every radio was recorded at every distance).
Compared at the same operating rule (posterior + gate, thresholds from validation), development data, 256 frames:
  plain (no drift removal) | drift transfer (k = 3, the proposed method) | anchor only | anchor + drift transfer
The anchor is a KNOWN radio of each fold (the first one in serial order); it is left out of every reported group.
PASS BAR (fixed before running): anchor + drift transfer lets in fewer closest strangers than drift transfer alone at the
same new-radio GAR (>= 80 %), in BOTH splits.
"""
assert "MV" in globals(), "run N0 first"
N26 = 256; FARS26 = [0.005, 0.002, 0.001, 0.0005, 0.0002]; GATES26 = [0.999, 0.99, 0.97, 0.95, 0.90, 0.85, 0.80]
VAR26 = {"plain (k = 0)": dict(k_dirs=0, anchor=False), "drift transfer (k = 3)": dict(k_dirs=3, anchor=False),
         "anchor only": dict(k_dirs=0, anchor=True), "anchor + drift transfer": dict(k_dirs=3, anchor=True)}
rows26 = []
for sname, (gal, val, tst) in NSPLITS.items():
    for fi, (new, strangers) in enumerate(NFOLDS):
        known_radios = sorted({k[0] for k in keys(gal)} - set(new) - set(strangers)); anc = known_radios[0]
        known = [k for k in keys(gal) if k[0] in known_radios]
        for vname, opt in VAR26.items():
            try:
                m = MV(known, N26, k_dirs=opt["k_dirs"], anchor=anc if opt["anchor"] else None)
                yv, Sv, Dv = m.run(val, exclude=(anc,)); kv = np.isin(yv, m.cls); yv, Sv, Dv = yv[kv], Sv[kv], Dv[kv]; iv = np.arange(len(yv))
                mk = np.zeros_like(Sv, bool); mk[:, m.cls] = True; mk[iv, yv] = False
                for h in new: m.enroll(h)
                R = n_roles(m, gal, new, strangers, exclude=(anc,)); R["reg"] = [c for c in R["reg"] if SER[c] != anc]
                R["close"] = {h: t for h, t in R["close"].items() if SER[t] != anc}
                yt, St, Dt = m.run(tst, exclude=(anc,))
                for far in FARS26:
                    TH = max(thr_for_far(Sv[mk], far), np.nextafter(0, 1))
                    for gq in GATES26:
                        A = (St >= TH) & (Dt <= float(np.quantile(Dv[iv, yv], gq)))
                        row = dict(split=sname, fold=fi, variant=vname, far=far, gate=gq)
                        for g, pairs in n_groups(R): row[g] = n_rate(yt, A, pairs)
                        rows26.append(row)
            except Exception as e:
                print("E26", sname, fi, vname, "skipped:", repr(e)[:120])
    print(f"E26 {sname} done")
E26 = pd.DataFrame(rows26); E26.to_csv(os.path.join(N_OUT, "E26_anchor_relative.csv"), index=False)
G26 = ["GAR known radios", "GAR new radios", "stranger -> any radio", "stranger -> closest radio", "look-alike -> new radio"]
print("\n=== E26 (a). Usual operating point (0.1 % val FAR, 99 % gate), development data, 256 frames, mean over folds (%) ===")
display(E26[(E26.far == 0.001) & (E26.gate == 0.99)].groupby(["split", "variant"], sort=False)[G26].mean().round(2))
print("\n=== E26 (b). SAME GAR: lowest closest-stranger acceptance among settings with new-radio GAR >= 80 % (%) ===")
avg = E26.groupby(["split", "variant", "far", "gate"], sort=False)[G26].mean().reset_index()
B26 = (avg[avg["GAR new radios"] >= 80].groupby(["split", "variant"], sort=False)
       .apply(lambda d: d.sort_values("stranger -> closest radio").iloc[0][["GAR new radios", "stranger -> closest radio", "look-alike -> new radio"]]))
display(B26.round(2))
cmp = lambda sname, v: float(B26.loc[(sname, v), "stranger -> closest radio"]) if (sname, v) in B26.index else np.nan
PASS26 = all(cmp(s, "anchor + drift transfer") < cmp(s, "drift transfer (k = 3)") for s in NSPLITS)
print("PASS (anchor + drift transfer beats drift transfer alone at the same GAR, both splits):", PASS26)
