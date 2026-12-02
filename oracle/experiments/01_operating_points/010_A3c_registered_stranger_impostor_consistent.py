"""A3c. REGISTERED / STRANGER / IMPOSTOR — CONSISTENT WITH A1/A2

Stage A3c of the ORACLE authentication pipeline (stage 10 of 82 in run order).
Source: notebook cell(s) 19. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== A3c. REGISTERED / STRANGER / IMPOSTOR — CONSISTENT WITH A1/A2 =====================
from collections import Counter
if "thr_for_far" not in globals():
    def thr_for_far(imp, far):
        s = np.sort(imp)[::-1]; k = int(np.floor(far * len(s))); return np.nextafter(s[k], np.inf) if k < len(s) else -np.inf
GAL62 = [d for d in D_GAL if d != 62]
def gauss_fit(X, y):                                                        # ORIGINAL A3 model (baseline only)
    cls = np.unique(y); mu = np.stack([X[y == c].mean(0) for c in cls])
    P = LedoitWolf().fit(X - mu[np.searchsorted(cls, y)]).precision_; return cls, mu, P
def probe_pairs(scen, ds):
    if scen == "S3": return [(keys(D_GAL), keys(ds))]
    if scen == "S3b": return [(keys(GAL62), keys(ds))]
    return [(keys([d], (re_,)), keys([d], (3 - re_,))) for d in ds for re_ in (1, 2)]
CHECKS = Counter()
def maha_all(mu, Pinv, Z): return np.stack([np.einsum("ij,jk,ik->i", Z - m, Pinv, Z - m) for m in mu], 1)
def twins_from(enr, regi):
    """closest-CFO registered radio, from this fold's enrollment recordings only, never the radio itself"""
    cfo = {c: np.mean([np.median(FF[k]["cf2"][:, 0]) for k in enr if S2I[k[0]] == c]) for c in regi}; tw = {}
    for c in regi:
        cand = [o for o in regi if o != c]; tw[c] = min(cand, key=lambda o: abs(cfo[o] - cfo[c]))
        assert tw[c] != c, "radio selected as its own twin"
        assert all(abs(cfo[tw[c]] - cfo[c]) <= abs(cfo[o] - cfo[c]) for o in cand), "twin is not the closest eligible radio"
        CHECKS["twins verified (not itself, closest eligible CFO)"] += 1
        old = regi[np.argsort(np.abs(cfo_gal[regi] - cfo_gal[c]))[1]]
        CHECKS["twin differs from earlier rule (CFO from 2-62 ft gallery, argsort[1])"] += int(old != tw[c])
    return tw
def collect(scen, ds, rep, n, reg, strangers, seed):
    """scores every decision with BOTH models; strangers = the only non-registered radios that may be probed"""
    rng = np.random.default_rng(seed); regi = np.array(sorted(S2I[s] for s in reg))
    R = {k: [] for k in ["true", "is_reg", "P", "dl", "do", "io", "claim_rand", "claim_twin"]}
    for enr_all, prb in probe_pairs(scen, ds):
        enr = [k for k in enr_all if k[0] in reg]
        assert not any(k[0] in strangers for k in enr), "a stranger is in the training data"
        if len({k[0] for k in enr}) < len(reg): continue
        G = [feats(k, rep, n, max(1, n // 8)) for k in enr]                  # exactly as fit_model (A1/A2)
        X = np.concatenate(G); y = np.concatenate([np.full(len(g), S2I[k[0]]) for g, k in zip(G, enr)])
        sc = StandardScaler().fit(X); Xs = sc.transform(X)
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Xs, y); Pl = np.linalg.inv(lda.covariance_)
        orig = gauss_fit(Xs, y); tw = twins_from(enr, regi)
        if CHECKS["LDA identical to A1/A2 fit_model"] < 3:                    # same implementation, numerically
            Qe = feats(prb[0], rep, n)
            if len(Qe):
                ref = fit_model("LDA", enr, rep, n)(Qe); mine = np.zeros_like(ref); mine[:, lda.classes_] = lda.predict_proba(sc.transform(Qe))
                assert np.allclose(ref, mine, atol=1e-9), "A3c LDA differs from the A1/A2 LDA"; CHECKS["LDA identical to A1/A2 fit_model"] += 1
        for k in prb:
            if k[0] not in reg and k[0] not in strangers: continue
            Q = feats(k, rep, n)
            if not len(Q): continue
            Z = sc.transform(Q); P = np.zeros((len(Q), len(SER))); P[:, lda.classes_] = lda.predict_proba(Z)
            Do = maha_all(orig[1], orig[2], Z); c = S2I[k[0]]; isr = k[0] in reg
            R["true"].append(np.full(len(Q), c)); R["is_reg"].append(np.full(len(Q), isr)); R["P"].append(P)
            R["dl"].append(maha_all(lda.means_, Pl, Z).min(1)); R["do"].append(Do.min(1)); R["io"].append(orig[0][Do.argmin(1)])
            R["claim_rand"].append(rng.choice(regi[regi != c], len(Q)) if isr else rng.choice(regi, len(Q)))
            R["claim_twin"].append(np.full(len(Q), tw[c] if isr else -1))
    out = {k: np.concatenate(v) for k, v in R.items() if len(v)}; out["regi"] = regi; return out
def status(o, rule, th, claim):
    """full / guest / rejected for each decision and its claim"""
    if rule == "original": known = o["do"] <= th["new_o"]; ok = o["io"] == claim
    else:
        known = o["dl"] <= th["new_l"]; ok = (claim >= 0) & (o["P"][np.arange(len(claim)), np.clip(claim, 0, None)] >= th["claim"])
    return known & ok, ~known, known & ~ok

PERM = np.random.default_rng(1).permutation(len(SER))                       # same folds as the original A3
TESTS3 = [("S2", "S2 new recording, 8-56 ft", D_TEST)] + [("S3", f"S3 never enrolled, {d} ft", [d]) for d in D_TEST] + \
         [("S3", "S3 never enrolled, 8-56 ft pooled", D_TEST), ("S3b", "S3b never enrolled, 62 ft", [62])]
REC, CAL, WP = [], [], []
for sc_, tname, tds in tqdm(TESTS3, desc="A3c registered / stranger / impostor"):
    rep, kind, n = CHOSEN["S3" if sc_ == "S3b" else sc_]
    if kind != "LDA": print(f"note: the classifier chosen for {sc_} is {kind}; A3c uses LDA as required")
    for f in range(8):
        roll = np.roll(PERM, -2 * f); test_str = [SER[i] for i in roll[:2]]; dev_str = [SER[i] for i in roll[2:4]]; reg = [SER[i] for i in roll[4:]]
        assert not set(test_str) & set(dev_str) and not (set(test_str) | set(dev_str)) & set(reg) and len(set(reg)) == 12, "fold split not disjoint"
        # ---- calibration: 38 ft, registered radios + DEVELOPMENT strangers only ----
        v = collect(sc_, D_VAL, rep, n, reg, dev_str, seed=f)
        if "is_reg" not in v or (~v["is_reg"]).sum() == 0: continue
        assert not set(v["true"][~v["is_reg"]]) & {S2I[s] for s in test_str}, "test stranger used in calibration"
        vr = v["is_reg"]; regi = v["regi"]; Pv, yv = v["P"][vr], v["true"][vr]
        imp = np.concatenate([Pv[yv != c, c] for c in regi])               # every registered-radio impostor claim at 38 ft
        th = dict(claim=thr_for_far(imp, 0.01), new_l=np.quantile(v["dl"][~vr], 0.05), new_o=np.quantile(v["do"][~vr], 0.05))
        CAL.append(dict(test=tname, fold=f, tau_claim=th["claim"], val_FAR_claim=(imp >= th["claim"]).mean() * 100, val_impostor_claims=len(imp),
                        dev_stranger_decisions=int((~vr).sum()), val_registered_decisions=int(vr.sum())))
        # ---- test: thresholds frozen above; registered radios + TEST strangers ----
        t = collect(sc_, tds, rep, n, reg, test_str, seed=100 + f)
        if "is_reg" not in t or t["is_reg"].sum() == 0 or (~t["is_reg"]).sum() == 0: continue
        r, s = t["is_reg"], ~t["is_reg"]; tr = {k: (v_[r] if not np.isscalar(v_) and k != "regi" else v_) for k, v_ in t.items()}
        ts = {k: (v_[s] if not np.isscalar(v_) and k != "regi" else v_) for k, v_ in t.items()}
        for rule in ["original", "corrected"]:
            def add(metric, hits, att): REC.append(dict(test=tname, fold=f, rule=rule, metric=metric, hits=float(hits), attempts=int(att)))
            full, guest, rej = status(tr, rule, th, tr["true"])
            add("registered full access", full.sum(), r.sum()); add("registered guest assignment", guest.sum(), r.sum()); add("registered rejected", rej.sum(), r.sum())
            add("random-impostor full access", status(tr, rule, th, tr["claim_rand"])[0].sum(), r.sum())
            add("twin-impostor full access", status(tr, rule, th, tr["claim_twin"])[0].sum(), r.sum())
            fs, gs, js = status(ts, rule, th, ts["claim_rand"])
            add("stranger guest assignment", gs.sum(), s.sum()); add("stranger rejected", js.sum(), s.sum()); add("stranger full access (claiming a registered id)", fs.sum(), s.sum())
            d = t["do"] if rule == "original" else t["dl"]
            REC.append(dict(test=tname, fold=f, rule=rule, metric="registered-vs-stranger AUROC", hits=roc_auc_score(r, -d) * 100, attempts=len(d)))
            best, bp, batt = -1, None, 0
            for a in regi:
                ma = tr["true"] == a
                if not ma.any(): continue
                for c in regi[regi != a]:
                    rate = status({k: (v_[ma] if not np.isscalar(v_) and k != "regi" else v_) for k, v_ in tr.items()}, rule, th, np.full(ma.sum(), c))[0].mean()
                    if rate > best: best, bp, batt = rate, (a, c), int(ma.sum())
            WP.append(dict(test=tname, fold=f, rule=rule, worst_pair=(f"{SER[bp[0]]} as {SER[bp[1]]}" if best > 0 else "none accepted"), rate=best * 100, attempts=batt))

REC, CAL, WP = pd.DataFrame(REC), pd.DataFrame(CAL), pd.DataFrame(WP)
print("=== CHECKS ===")
for k_, v_ in CHECKS.items(): print(f"  {k_}: {v_}")
print("  folds: 12 registered / 2 development strangers / 2 test strangers, disjoint in every fold (asserted)")
print("  development strangers never in LDA training; test strangers never in calibration (asserted)")
print("\n=== CALIBRATION (38 ft only, per fold; mean over folds) ===")
print(CAL.groupby("test", sort=False).agg(tau_claim=("tau_claim", "mean"), val_FAR_claim_pct=("val_FAR_claim", "mean"),
      val_impostor_claims=("val_impostor_claims", "mean"), dev_stranger_decisions=("dev_stranger_decisions", "mean")).round(3).to_string())
if (CAL.tau_claim > 1).any():
    print("WARNING: in some folds more than 1 % of the 38 ft impostor claims have an LDA score of exactly 1.0, so the 1 % FAR threshold lies above 1"
          " and NO claim can pass (registered devices are rejected). This is a property of the A1/A2 thresholding rule with saturated"
          " probabilities, reported as is, not adjusted: folds affected ->", CAL[CAL.tau_claim > 1].groupby("test").size().to_dict())
# pooled rate = all hits / all attempts over the 8 folds; fold_std = spread of the per-fold rates
pr_ = REC[REC.metric != "registered-vs-stranger AUROC"].groupby(["test", "metric", "rule"], sort=False).agg(hits=("hits", "sum"), attempts=("attempts", "sum"))
pr_["rate"] = pr_.hits / pr_.attempts * 100
REC["fold_rate"] = np.where(REC.metric == "registered-vs-stranger AUROC", REC.hits, REC.hits / REC.attempts.clip(lower=1) * 100)
sd_ = REC.groupby(["test", "metric", "rule"], sort=False).fold_rate.std()
au_ = REC[REC.metric == "registered-vs-stranger AUROC"].groupby(["test", "metric", "rule"], sort=False).agg(rate=("hits", "mean"), attempts=("attempts", "sum"))
ALL = pd.concat([pr_[["rate", "attempts"]], au_]); ALL["fold_std"] = sd_
SIDE = ALL.unstack("rule"); SIDE = pd.DataFrame({"original A3 %": SIDE[("rate", "original")], "corrected A3c %": SIDE[("rate", "corrected")],
                     "change": SIDE[("rate", "corrected")] - SIDE[("rate", "original")], "attempts (8 folds)": SIDE[("attempts", "corrected")],
                     "fold std orig": SIDE[("fold_std", "original")], "fold std corr": SIDE[("fold_std", "corrected")]})
ORDER = ["registered full access", "registered guest assignment", "registered rejected", "random-impostor full access", "twin-impostor full access",
         "stranger guest assignment", "stranger rejected", "stranger full access (claiming a registered id)", "registered-vs-stranger AUROC"]
SIDE = SIDE.reindex(pd.MultiIndex.from_product([[t_ for _, t_, _ in TESTS3], ORDER], names=["test", "metric"])).dropna(how="all")
print("\n=== A3 ORIGINAL vs A3c CORRECTED — same folds, decisions and claims; pooled over 8 folds (%) ===")
print("(AUROC: mean over folds; attempts = registered + stranger decisions)")
print(SIDE.round(2).to_string())
W = WP.groupby(["test", "rule"], sort=False).agg(worst_pair_mean=("rate", "mean"), worst_pair_max=("rate", "max"), attempts_per_pair=("attempts", "median"),
                                                 most_frequent_worst=("worst_pair", lambda x: Counter(x).most_common(1)[0][0])).unstack("rule")
print("\n=== WORST-PAIR IMPOSTOR FULL ACCESS — every registered attacker x every registered claim, searched again at each test distance ===")
print("(per fold: highest full-access rate of any attacker-target pair; then mean and max over the 8 folds)")
print(W.round(1).to_string())
REC.to_csv(os.path.join(WORK, "auth_A3c_records.csv"), index=False); SIDE.to_csv(os.path.join(WORK, "auth_A3c_side_by_side.csv"))
WP.to_csv(os.path.join(WORK, "auth_A3c_worst_pairs.csv"), index=False); CAL.to_csv(os.path.join(WORK, "auth_A3c_calibration.csv"), index=False)
