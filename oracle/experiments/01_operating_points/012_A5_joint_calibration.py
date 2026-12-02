"""A5. JOINT CALIBRATION + FAILURE BREAKDOWN (needs the A3c cell above)

Stage A5 of the ORACLE authentication pipeline (stage 12 of 82 in run order).
Source: notebook cell(s) 22. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== A5. JOINT CALIBRATION + FAILURE BREAKDOWN (needs the A3c cell above) =====================
FAR_MAX = 0.01
def decide(o, rule, th, claim):
    """returns known, claim_ok for every decision and its claim"""
    if rule == "A3 original": return o["do"] <= th["new_o"], o["io"] == claim
    cl = np.clip(claim, 0, None); s = o["P"][np.arange(len(claim)), cl]; best = o["P"].argmax(1) == claim
    u, t, bm = {"A3c": (th["new_l"], th["claim"], False), "A3c-BM": (th["new_l"], th["claim"], True),
                "J1 joint": (th["j1_u"], th["j1_t"], False), "J2 joint + best match": (th["j2_u"], th["j2_t"], True)}[rule]
    ok = (claim >= 0) & (s >= t) & (best if bm else True)
    return o["dl"] <= u, ok
RULES = ["A3 original", "A3c", "A3c-BM", "J1 joint", "J2 joint + best match"]
def joint(v, regi, bm):
    """grid search on validation: max registered full access s.t. registered-impostor and dev-stranger-impostor full access <= 1 %"""
    r = v["is_reg"]; P, y, dl = v["P"], v["true"], v["dl"]; top = P.argmax(1)
    gi = np.where(r)[0]; gs = P[gi, y[gi]]; gb = top[gi] == y[gi]
    ii, cc = zip(*[(i, c) for i in gi for c in regi if c != y[i]]); ii, cc = np.array(ii), np.array(cc); isc = P[ii, cc]; ib = top[ii] == cc
    si = np.where(~r)[0]; jj, sc_ = zip(*[(j, c) for j in si for c in regi]); jj, sc_ = np.array(jj), np.array(sc_); ssc = P[jj, sc_]; sb = top[jj] == sc_
    if not bm: gb, ib, sb = np.ones_like(gb), np.ones_like(ib), np.ones_like(sb)
    T = np.unique(np.r_[np.quantile(np.r_[gs, isc, ssc], np.linspace(0, 1, 201)), np.nextafter(1.0, 2)])
    U = np.unique(np.quantile(dl, np.linspace(0, 1, 101)))
    best, arg = (-1, None), None
    for u in U:
        kg, ki, ks = dl[gi] <= u, dl[ii] <= u, dl[jj] <= u
        GA = ((kg & gb)[:, None] & (gs[:, None] >= T[None])).mean(0)
        RI = ((ki & ib)[:, None] & (isc[:, None] >= T[None])).mean(0)
        SI = ((ks & sb)[:, None] & (ssc[:, None] >= T[None])).mean(0)
        for k in np.where((RI <= FAR_MAX) & (SI <= FAR_MAX))[0]:
            key = (GA[k], T[k], -u)                                          # max access; ties -> stricter
            if arg is None or key > best: best, arg = key, (u, T[k], GA[k], RI[k], SI[k])
    feasible = arg is not None
    if not feasible: arg = (U[0], T[-1], 0.0, 0.0, 0.0)
    return dict(u=arg[0], t=arg[1], val_GA=arg[2] * 100, val_RI=arg[3] * 100, val_SI=arg[4] * 100, feasible=feasible,
                ri_trials=len(isc), si_trials=len(ssc))

REC5, WP5, FAIL5, CAL5 = [], [], [], []
for sc_, tname, tds in tqdm(TESTS3, desc="A5 joint calibration"):
    rep, kind, n = CHOSEN["S3" if sc_ == "S3b" else sc_]
    for f in range(8):
        roll = np.roll(PERM, -2 * f); test_str = [SER[i] for i in roll[:2]]; dev_str = [SER[i] for i in roll[2:4]]; reg = [SER[i] for i in roll[4:]]
        assert not set(test_str) & set(dev_str) and not (set(test_str) | set(dev_str)) & set(reg)
        v = collect(sc_, D_VAL, rep, n, reg, dev_str, seed=f)                # 38 ft: registered + DEVELOPMENT strangers only
        if "is_reg" not in v or (~v["is_reg"]).sum() == 0: continue
        vr = v["is_reg"]; regi = v["regi"]; Pv, yv = v["P"][vr], v["true"][vr]
        imp = np.concatenate([Pv[yv != c, c] for c in regi])
        th = dict(claim=thr_for_far(imp, 0.01), new_l=np.quantile(v["dl"][~vr], 0.05), new_o=np.quantile(v["do"][~vr], 0.05))
        j1, j2 = joint(v, regi, False), joint(v, regi, True); th.update(j1_u=j1["u"], j1_t=j1["t"], j2_u=j2["u"], j2_t=j2["t"])
        for nm, j in [("J1 joint", j1), ("J2 joint + best match", j2)]: CAL5.append(dict(test=tname, fold=f, rule=nm, **j))
        t = collect(sc_, tds, rep, n, reg, test_str, seed=100 + f)            # thresholds frozen above
        if "is_reg" not in t or t["is_reg"].sum() == 0 or (~t["is_reg"]).sum() == 0: continue
        r, s = t["is_reg"], ~t["is_reg"]; sub = lambda m: {k: (v_[m] if k != "regi" else v_) for k, v_ in t.items()}; tr, ts = sub(r), sub(s)
        for rule in RULES:
            def add(metric, hits, att): REC5.append(dict(test=tname, fold=f, rule=rule, metric=metric, hits=float(hits), attempts=int(att)))
            kn, ok = decide(tr, rule, th, tr["true"])
            add("registered full access", (kn & ok).sum(), r.sum()); add("registered guest assignment", (~kn).sum(), r.sum()); add("registered rejected", (kn & ~ok).sum(), r.sum())
            FAIL5.append(dict(test=tname, fold=f, rule=rule, genuine=int(r.sum()), fails_claim_only=int((kn & ~ok).sum()),
                              fails_known_only=int((~kn & ok).sum()), fails_both=int((~kn & ~ok).sum())))
            for nm, cl in [("random-impostor full access", tr["claim_rand"]), ("twin-impostor full access", tr["claim_twin"])]:
                kn, ok = decide(tr, rule, th, cl); add(nm, (kn & ok).sum(), r.sum())
            kn, ok = decide(ts, rule, th, ts["claim_rand"])
            add("stranger guest assignment", (~kn).sum(), s.sum()); add("stranger full access (random registered claim)", (kn & ok).sum(), s.sum())
            for who, dd, pool in [("registered attacker", tr, regi), ("stranger attacker", ts, regi)]:
                best, bp, batt = 0.0, None, 0
                for a in np.unique(dd["true"]):
                    ma = dd["true"] == a; da = {k: (v_[ma] if k != "regi" else v_) for k, v_ in dd.items()}
                    for c in pool[pool != a]:
                        kn, ok = decide(da, rule, th, np.full(ma.sum(), c)); rate = (kn & ok).mean()
                        if bp is None or rate > best: best, bp, batt = rate, (a, c), int(ma.sum())
                WP5.append(dict(test=tname, fold=f, rule=rule, attacker=who, rate=best * 100, attempts=batt,
                                pair=(f"{SER[bp[0]]} as {SER[bp[1]]}" if best > 0 else "none accepted")))

REC5, WP5, FAIL5, CAL5 = map(pd.DataFrame, [REC5, WP5, FAIL5, CAL5])
print("=== A5 CALIBRATION on 38 ft (mean over folds; val rates in %) ===")
print(CAL5.groupby(["test", "rule"], sort=False).agg(feasible_folds=("feasible", "sum"), tau_claim=("t", "mean"), tau_unknown=("u", "mean"),
      val_registered_full=("val_GA", "mean"), val_reg_impostor_full=("val_RI", "mean"), val_stranger_impostor_full=("val_SI", "mean"),
      reg_impostor_trials=("ri_trials", "mean"), stranger_impostor_trials=("si_trials", "mean")).round(3).to_string())
print(f"resolution: 1 % of the development-stranger trials = {CAL5.si_trials.mean() * 0.01:.1f} trials per fold (coarse).")
P5 = REC5.groupby(["test", "metric", "rule"], sort=False).agg(hits=("hits", "sum"), attempts=("attempts", "sum"))
P5["rate"] = P5.hits / P5.attempts * 100
T5 = P5.rate.unstack("rule")[RULES]; T5["attempts"] = P5.attempts.groupby(level=[0, 1], sort=False).first()
ORD5 = ["registered full access", "registered guest assignment", "registered rejected", "random-impostor full access", "twin-impostor full access",
        "stranger guest assignment", "stranger full access (random registered claim)"]
T5 = T5.reindex(pd.MultiIndex.from_product([[t_ for _, t_, _ in TESTS3], ORD5])).dropna(how="all")
print("\n=== A5. ACCESS CONTROL — same folds, decisions and claims; pooled over 8 folds (%) ===")
print(T5.round(2).to_string())
W5 = WP5.groupby(["test", "attacker", "rule"], sort=False).agg(mean_worst=("rate", "mean"), max_worst=("rate", "max"), attempts_per_pair=("attempts", "median"))
print("\n=== A5. WORST-PAIR FULL ACCESS per test distance (registered attackers, and strangers claiming every registered id); mean | max over folds (%) ===")
print((W5.mean_worst.round(1).astype(str) + " | " + W5.max_worst.round(1).astype(str)).unstack("rule")[RULES].to_string())
print(f"attempts per pair: ~{int(W5.attempts_per_pair.median())} (one accepted decision = {100 / max(1, int(W5.attempts_per_pair.median())):.0f} points)")
F5 = FAIL5.groupby(["test", "rule"], sort=False).sum(numeric_only=True).drop(columns="fold")
for c in ["fails_claim_only", "fails_known_only", "fails_both"]: F5[c + " %"] = F5[c] / F5.genuine * 100
print("\n=== A5. WHY GENUINE ATTEMPTS DO NOT GET FULL ACCESS (% of all genuine attempts) ===")
print(F5[["genuine", "fails_claim_only %", "fails_known_only %", "fails_both %"]].round(2).unstack("rule").swaplevel(0, 1, axis=1)[RULES].to_string())
T5.to_csv(os.path.join(WORK, "auth_A5_access.csv")); WP5.to_csv(os.path.join(WORK, "auth_A5_worst_pairs.csv"), index=False)
F5.to_csv(os.path.join(WORK, "auth_A5_failures.csv")); CAL5.to_csv(os.path.join(WORK, "auth_A5_calibration.csv"), index=False)
