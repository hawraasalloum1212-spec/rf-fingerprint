"""E30. Certified progressive authentication over traits: reject early from the cheap traits, never change a decision

The face-recognition idea (stop matching early when a bound already decides) applied to RF traits. Traits cost different
amounts to measure: the CFO needs only the preamble and cyclic prefixes, the LO leakage an FFT, the IQ imbalance full
equalization and symbol decisions, the drift traits the whole frame. Measured in that order (stages below).
The bound: for any subset S of traits, the Mahalanobis distance on S (with the covariance block S) is never larger than
the distance on all traits (a property of the Schur complement). So if the distance on the first traits already exceeds
the gate radius, the claim would fail the gate anyway: it is REJECTED EARLY with certainty. Accepts still need all traits.
Model: all traits, no drift removal (k = 0) so the covariance is full rank and the bound exact; posterior + gate.
Open set (new radios from one recording, strangers), never-enrolled distances, development data, 256 frames.
PASS BAR (fixed before running): zero decisions changed, and more than half of the stranger claims are rejected before
the IQ-imbalance stage, in BOTH splits.
"""
assert "MV" in globals() and TRAITS is not None, "run N0 first"
N30 = 256
nm30 = {n: i for i, n in enumerate(CF2_NAMES)}
STAGES30 = [("1 CFO (cyclic prefix)", ["cfo_cp_khz"]), ("2 + CFO (pilots)", ["cfo_fine_khz"]), ("3 + LO leakage", ["lo_leak_re", "lo_leak_im"]),
            ("4 + IQ imbalance", ["iq_ratio_re", "iq_ratio_im", "iq_ratio_abs"]), ("5 + drift traits (all)", [CF2_NAMES[t] for t in TRAITS])]
cum30, acc_ = [], []
for _, add in STAGES30:
    acc_ = list(dict.fromkeys(acc_ + [nm30[a] for a in add if a in nm30 and nm30[a] in TRAITS])); cum30.append(list(acc_))
rows30, viol30 = [], 0
for sname, (gal, val, tst) in NSPLITS.items():
    for fi, (new, strangers) in enumerate(NFOLDS):
        try:
            known = [k for k in keys(gal) if k[0] not in set(new) | set(strangers)]
            m = MV(known, N30, k_dirs=0); cal = n_calibrate(m, val, stride=32)
            for h in new: m.enroll(h)
            R = n_roles(m, gal, new, strangers)
            Ys, Zs = [], []
            for k in keys(tst):
                Z = m.project(k)
                if len(Z): Zs.append(Z); Ys.append(np.full(len(Z), S2I[k[0]]))
            Z, yt = np.concatenate(Zs), np.concatenate(Ys); St, Dt = m.score(Z); final = (St >= cal["TH"]) & (Dt <= cal["RAD"])
            stage = np.full(St.shape, len(cum30), int)                         # stage at which the claim is decided (len = needs all)
            for si, cols in enumerate(cum30[:-1]):
                Pi = np.linalg.inv(m.C[np.ix_(cols, cols)])
                for c in m.cls:
                    df = Z[:, cols] - m.a[c][cols]; part = np.einsum("ni,ij,nj->n", df, Pi, df)
                    rej = (part > cal["RAD"]) & (stage[:, c] == len(cum30))
                    stage[rej, c] = si + 1
            early = stage < len(cum30); viol30 += int((early & final).sum())
            for g, pairs in n_groups(R):
                for si in range(1, len(cum30)):
                    v = [np.mean(stage[yt == r, t] <= si) for r, t in pairs if (yt == r).any()]
                    rows30.append(dict(split=sname, fold=fi, group=g, stage=STAGES30[si - 1][0], rejected_by_this_stage=100 * float(np.mean(v)) if v else np.nan))
        except Exception as e:
            print("E30", sname, fi, "skipped:", repr(e)[:100])
    print(f"E30 {sname} done")
E30 = pd.DataFrame(rows30); E30.to_csv(os.path.join(N_OUT, "E30_certified_progressive.csv"), index=False)
print("\n=== E30. Share of claims already REJECTED (with certainty) after each stage, cumulative (%), mean over folds ===")
T30 = E30.groupby(["split", "group", "stage"], sort=False).rejected_by_this_stage.mean().unstack("stage").round(1); display(T30)
print(f"decisions changed by early rejection (must be 0): {viol30}")
s30 = lambda s: float(T30.loc[(s, "stranger -> any radio"), "3 + LO leakage"])
PASS30 = viol30 == 0 and all(s30(s) > 50 for s in NSPLITS)
print("PASS (no decision changed, most stranger claims rejected before the IQ-imbalance stage, both splits):", PASS30)
print("security note: if the stage of rejection is observable (timing), an attacker learns which trait failed first;")
print("a deployment should answer only after a fixed time, as in the face-recognition stopping-point results.")
