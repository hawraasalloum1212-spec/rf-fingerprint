"""A3. REGISTERED / STRANGER / IMPOSTOR

Stage A3 of the ORACLE authentication pipeline (stage 9 of 82 in run order).
Source: notebook cell(s) 17. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== A3. REGISTERED / STRANGER / IMPOSTOR =====================
GAL62 = [d for d in D_GAL if d != 62]
def gauss_fit(X, y):
    cls = np.unique(y); mu = np.stack([X[y == c].mean(0) for c in cls])
    P = LedoitWolf().fit(X - mu[np.searchsorted(cls, y)]).precision_; return cls, mu, P
def mahal(model, Q):
    cls, mu, P = model; D = np.stack([np.einsum("ij,jk,ik->i", Q - m, P, Q - m) for m in mu], 1); return cls, D
def probe_pairs(scen, ds):
    if scen == "S3": return [(keys(D_GAL), keys(ds))]
    if scen == "S3b": return [(keys(GAL62), keys(ds))]
    return [(keys([d], (re_,)), keys([d], (3 - re_,))) for d in ds for re_ in (1, 2)]
def run_fold(scen, ds, rep, n, reg, strangers, seed):
    rng = np.random.default_rng(seed); regi = np.array(sorted(S2I[s] for s in reg))
    cfo_r = cfo_gal[regi]; twin_r = {c: regi[np.argsort(np.abs(cfo_r - cfo_gal[c]))[1]] for c in regi}
    out = dict(reg_true=[], reg_ident=[], reg_d=[], claim_rand=[], claim_twin=[], str_d=[], str_ident=[], str_claim=[], str_true=[])
    for enr_all, prb in probe_pairs(scen, ds):
        enr = [k for k in enr_all if k[0] in reg]
        if len({k[0] for k in enr}) < len(reg): continue
        Gx = [feats(k, rep, n, max(1, n // 8)) for k in enr]
        X = np.concatenate(Gx); y = np.concatenate([np.full(len(g), S2I[k[0]]) for g, k in zip(Gx, enr)])
        sc = StandardScaler().fit(X); mdl = gauss_fit(sc.transform(X), y)
        for k in prb:
            if k[0] not in reg and k[0] not in strangers: continue
            Q = feats(k, rep, n)
            if not len(Q): continue
            cls, D = mahal(mdl, sc.transform(Q)); dmin = D.min(1); ident = cls[D.argmin(1)]; c = S2I[k[0]]
            if k[0] in reg:
                others = regi[regi != c]
                out["reg_true"].append(np.full(len(Q), c)); out["reg_ident"].append(ident); out["reg_d"].append(dmin)
                out["claim_rand"].append(rng.choice(others, len(Q))); out["claim_twin"].append(np.full(len(Q), twin_r[c]))
            else:
                out["str_d"].append(dmin); out["str_ident"].append(ident); out["str_claim"].append(rng.choice(regi, len(Q))); out["str_true"].append(np.full(len(Q), c))
    return {k: np.concatenate(v) if v else np.zeros(0) for k, v in out.items()}

PERM = np.random.default_rng(1).permutation(len(SER)); TW = []
TESTS3 = [("S2", "S2 new recording, 8-56 ft", D_TEST)] + [("S3", f"S3 never enrolled, {d} ft", [d]) for d in D_TEST] + \
         [("S3", "S3 never enrolled, 8-56 ft pooled", D_TEST), ("S3b", "S3b never enrolled, 62 ft", [62])]
for sc_, tname, tds in tqdm(TESTS3, desc="registered / stranger / impostor"):
    rep, _, n = CHOSEN["S3" if sc_ == "S3b" else sc_]
    for f in range(8):
        roll = np.roll(PERM, -2 * f); test_str = [SER[i] for i in roll[:2]]; dev_str = [SER[i] for i in roll[2:4]]; reg = [SER[i] for i in roll[4:]]
        v = run_fold(sc_, D_VAL, rep, n, reg, dev_str, seed=f)
        if not len(v["str_d"]): continue
        tau = np.quantile(v["str_d"], 0.05)                                   # <= 5 % of development strangers look registered
        t = run_fold(sc_, tds, rep, n, reg, test_str, seed=100 + f)
        if not len(t["reg_d"]) or not len(t["str_d"]): continue
        known = t["reg_d"] <= tau; s_known = t["str_d"] <= tau
        lab = np.r_[np.ones(len(t["reg_d"])), np.zeros(len(t["str_d"]))]; score = -np.r_[t["reg_d"], t["str_d"]]
        regi = np.array(sorted(S2I[s] for s in reg))
        # every (attacker, claimed) pair, measured at THIS test distance: registered attackers and stranger attackers
        pr = {(a, c): (known[t["reg_true"] == a] & (t["reg_ident"][t["reg_true"] == a] == c)).mean()
              for a in np.unique(t["reg_true"]) for c in regi if c != a}
        ps = {(a, c): (s_known[t["str_true"] == a] & (t["str_ident"][t["str_true"] == a] == c)).mean()
              for a in np.unique(t["str_true"]) for c in regi}
        wr, ws = max(pr, key=pr.get), max(ps, key=ps.get)
        TW.append(dict(test=tname, fold=f,
                       registered_full_access=(known & (t["reg_ident"] == t["reg_true"])).mean(),
                       registered_sent_to_guest=(~known).mean(),
                       impostor_full_access_random=(known & (t["reg_ident"] == t["claim_rand"])).mean(),
                       impostor_full_access_twin=(known & (t["reg_ident"] == t["claim_twin"])).mean(),
                       stranger_guest=(~s_known).mean(),
                       stranger_impostor_full_access=(s_known & (t["str_ident"] == t["str_claim"])).mean(),
                       impostor_full_access_worst_pair=pr[wr], worst_registered_pair=(f"{SER[wr[0]]} as {SER[wr[1]]}" if pr[wr] > 0 else "none accepted"),
                       stranger_impostor_full_access_worst_pair=ps[ws], worst_stranger_pair=(f"{SER[ws[0]]} as {SER[ws[1]]}" if ps[ws] > 0 else "none accepted"),
                       auroc_registered_vs_stranger=roc_auc_score(lab, score)))
TW = pd.DataFrame(TW)
TWs = (TW.drop(columns=["fold", "worst_registered_pair", "worst_stranger_pair"]).groupby("test", sort=False).agg(["mean", "std"]) * 100).round(2)
print("=== A3. REGISTERED / STRANGER / IMPOSTOR — mean ± std over 8 folds (%) ===")
print(TWs.T.to_string())
TW.to_csv(os.path.join(WORK, "auth_registered_stranger_impostor.csv"), index=False)
# ---- the strongest impostor is searched again at EVERY test distance (not taken from 38 ft) ----
print("\n=== A3 WORST ATTACKER PER TEST DISTANCE (searched separately at each distance, same fold = same registered set) ===")
for f in sorted(TW.fold.unique()):
    sub = TW[(TW.fold == f) & TW.test.str.match(r"S3 never enrolled, \d+ ft$|S3b")].set_index("test")
    if sub.empty: continue
    print(f"\nfold {f}:\n" + sub[["worst_registered_pair", "impostor_full_access_worst_pair", "worst_stranger_pair",
                                 "stranger_impostor_full_access_worst_pair"]].assign(**{c: lambda d, c=c: (d[c] * 100).round(1) for c in
                                 ["impostor_full_access_worst_pair", "stranger_impostor_full_access_worst_pair"]}).to_string())
    print(f"  different worst registered attackers across distances in this fold: {sub.worst_registered_pair.nunique()} of {len(sub)}")
print("\ntargets: registered_full_access ≥ 90, stranger_guest ≥ 90, auroc ≥ 90; impostor and stranger-impostor full access ≤ 10")
for tname in TW.test.unique():
    r = TW[TW.test == tname].mean(numeric_only=True) * 100
    ok = [r.registered_full_access >= 90, r.stranger_guest >= 90, r.auroc_registered_vs_stranger >= 90,
          r.impostor_full_access_random <= 10, r.stranger_impostor_full_access <= 10]
    print(f"{tname}: {sum(ok)}/5 targets met | twin impostor {r.impostor_full_access_twin:.2f} % | WORST registered pair at this distance "
          f"{r.impostor_full_access_worst_pair:.1f} % | WORST stranger pair {r.stranger_impostor_full_access_worst_pair:.1f} % (mean over folds)")
