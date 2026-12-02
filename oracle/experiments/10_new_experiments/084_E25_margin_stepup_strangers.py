"""E25. Competitor margin and step-up against STRANGERS, on the final open-set system

A4 and A6 tested the margin (best score minus second best >= delta) against INSIDERS only, where it added nothing.
Here the same rules are added to the final system (drift removal + posterior + distance gate), in the full open set,
with new radios registered from one recording and strangers that were never trained or registered.
Rules (all thresholds from the validation distance only):
  R0  current system: posterior >= tau (0.1 % insider FAR) and distance gate (99 % genuine)
  R1  R0 + the claimed radio is the best match
  R2  R1 + margin: posterior(claim) - max posterior(other) >= delta  (delta = 2 % of genuine validation decisions below it)
  R3  step-up: decisions that pass R1 but fail the margin are sent to a second factor instead of being rejected
PASS BAR (fixed before running): at the SAME genuine acceptance, R2 lets in fewer closest strangers than R0 with a
stricter threshold, in BOTH splits. Development data only, 256 frames.
"""
assert "MV" in globals(), "run N0 first"
N25 = 256; FARS25 = [0.002, 0.001, 0.0005, 0.0002, 0.0001]; GATES25 = [0.995, 0.99, 0.97, 0.95, 0.90]
rows25, sweep25 = [], []
for sname, (gal, val, tst) in NSPLITS.items():
    for fi, (new, strangers) in enumerate(NFOLDS):
        try:
            known = [k for k in keys(gal) if k[0] not in set(new) | set(strangers)]
            m = MV(known, N25); cal = n_calibrate(m, val)
            yv, Sv = cal["y"], cal["S"]; iv = np.arange(len(yv))
            okv = (Sv[iv, yv] >= cal["TH"]) & (cal["D"][iv, yv] <= cal["RAD"]) & (Sv.argmax(1) == yv)
            other = Sv.copy(); other[iv, yv] = -np.inf; mv_ = Sv[iv, yv] - other.max(1)
            delta = float(np.quantile(mv_[okv], 0.02)) if okv.any() else 0.0
            for h in new: m.enroll(h)
            R = n_roles(m, gal, new, strangers); yt, St, Dt = m.run(tst)
            best = St.argmax(1)[:, None] == np.arange(len(SER))[None]
            top = np.sort(St, 1); second = np.where(St >= top[:, [-1]], top[:, [-2]], top[:, [-1]])   # best competitor of each claim
            marg = St - second
            base = (St >= cal["TH"]) & (Dt <= cal["RAD"])
            RULES = {"R0 current (posterior + gate)": base, "R1 + best match": base & best, "R2 + margin": base & best & (marg >= delta)}
            unsure = base & best & (marg < delta)
            for rn, A in RULES.items():
                row = dict(split=sname, fold=fi, rule=rn, delta=delta)
                for g, pairs in n_groups(R): row[g] = n_rate(yt, A, pairs)
                rows25.append(row)
            row = dict(split=sname, fold=fi, rule="R3 step-up (sent to a second factor)", delta=delta)
            for g, pairs in n_groups(R): row[g] = n_rate(yt, unsure, pairs)
            rows25.append(row)
            for far in FARS25:                                     # R0 with stricter settings: the same-GAR reference
                mk = np.zeros_like(Sv, bool); mk[:, m.cls] = True; mk[iv, yv] = False
                TH = max(thr_for_far(Sv[mk], far), np.nextafter(0, 1))
                for gq in GATES25:
                    RAD = float(np.quantile(cal["D"][iv, yv], gq)); A = (St >= TH) & (Dt <= RAD)
                    row = dict(split=sname, fold=fi, far=far, gate=gq)
                    for g, pairs in n_groups(R): row[g] = n_rate(yt, A, pairs)
                    sweep25.append(row)
        except Exception as e:
            print("E25 fold", sname, fi, "skipped:", repr(e)[:120])
    print(f"E25 {sname} done")
E25 = pd.DataFrame(rows25); E25s = pd.DataFrame(sweep25)
E25.to_csv(os.path.join(N_OUT, "E25_margin_stepup_strangers.csv"), index=False); E25s.to_csv(os.path.join(N_OUT, "E25_same_gar_sweep.csv"), index=False)
G25 = ["GAR known radios", "GAR new radios", "stranger -> any radio", "stranger -> closest radio", "look-alike -> new radio"]
print("\n=== E25. Rules against strangers, development data, 256 frames, mean over 20 folds (%) ===")
display(E25.groupby(["split", "rule"], sort=False)[G25].mean().round(2))
print("R3 row = share of decisions sent to a second factor (accepted by R1, too close to call)")
# same-GAR check: GAR = mean of known and new radios
gar = lambda d: d[["GAR known radios", "GAR new radios"]].mean(1)
verdict = []
for sname in NSPLITS:
    r2 = E25[(E25.split == sname) & (E25.rule == "R2 + margin")]; g2 = float(gar(r2).mean()); c2 = float(r2["stranger -> closest radio"].mean())
    sw = E25s[E25s.split == sname].groupby(["far", "gate"])[G25].mean(); sw["GAR"] = sw[["GAR known radios", "GAR new radios"]].mean(1)
    ok = sw[sw.GAR >= g2]
    c0 = float(ok["stranger -> closest radio"].min()) if len(ok) else np.nan
    verdict.append(dict(split=sname, GAR_R2=round(g2, 2), closest_stranger_R2=round(c2, 2),
                        best_R0_at_same_or_higher_GAR=round(c0, 2), margin_better=bool(np.isfinite(c0) and c2 < c0)))
V25 = pd.DataFrame(verdict); print("\n=== E25. Same-GAR comparison: R2 (margin) vs the current rule with a stricter threshold ===")
display(V25)
PASS25 = bool(V25.margin_better.all()); print("PASS (margin helps against strangers in both splits):", PASS25)
