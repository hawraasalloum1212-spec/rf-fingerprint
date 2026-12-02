"""E28. Security-constrained fingerprint shrinking: which traits can be dropped, chosen by accuracy or by the worst pair?

Ordinary feature selection keeps the traits that keep ACCURACY. Here two selection rules shrink the 10 informative traits
by backward elimination, using the VALIDATION distance only (all 16 radios registered, 256 frames):
  accuracy rule : drop traits while validation GAR (at 0.1 % insider FAR) stays within 2 points of the full set
  security rule : the same, AND the validation WORST PAIR (the single attacker-target pair accepted most often) must not
                  get worse than with the full set
The selected subsets are then tested in the full open set (new radios from one recording, strangers never registered),
at the never-enrolled distances, against: all traits, random subsets of the same size, and the top traits by Fisher ratio.
PASS BAR (fixed before running): the security-selected subset has a lower test worst pair than the accuracy-selected one
in BOTH splits, with GAR within 2 points of it. Development data only.
"""
assert "MV" in globals() and TRAITS is not None, "run N0 first"
N28, STR28 = 256, 32
def val_metrics28(cols, gal, val):
    m = MV(keys(gal), N28, k_dirs=min(3, max(0, len(cols) - 2)), cols=cols)
    yv, Sv, Dv = m.run(val, stride=STR28); iv = np.arange(len(yv)); mk = np.ones_like(Sv, bool); mk[iv, yv] = False
    TH = max(thr_for_far(Sv[mk], 0.001), np.nextafter(0, 1)); A = (Sv >= TH) & (Dv <= np.quantile(Dv[iv, yv], 0.99))
    return dict(GAR=100 * A[iv, yv].mean(), FAR=100 * A[mk].mean(), worst=100 * np.nanmax(n_pair_matrix(yv, A)))
def backward28(rule, gal, val, full):
    S, path = list(TRAITS), [(list(TRAITS), full)]
    while len(S) > 1:
        best = None
        for t in S:
            c = [x for x in S if x != t]; v = val_metrics28(c, gal, val)
            if v["GAR"] < full["GAR"] - 2.0 or (rule == "security" and v["worst"] > full["worst"] + 1e-9): continue
            key = (v["GAR"],) if rule == "accuracy" else (-v["worst"], v["GAR"])
            if best is None or key > best[0]: best = (key, c, v)
        if best is None: break
        S = best[1]; path.append((list(S), best[2]))
    return S, path
def fisher_top28(gal, size):
    m = MV(keys(gal), N28, k_dirs=0); Z, y = [], []
    for k in keys(gal):
        g = m.F(k, N28, STR28)
        if len(g): Z.append(m.sc.transform(g)); y.append(np.full(len(g), S2I[k[0]]))
    Z, y = np.concatenate(Z), np.concatenate(y); mus = np.stack([Z[y == c].mean(0) for c in np.unique(y)])
    within = np.mean([Z[y == c].var(0) for c in np.unique(y)], 0); ratio = mus.var(0) / np.maximum(within, 1e-12)
    return [t for t in np.argsort(-ratio) if t in TRAITS][:size]
SEL28, rows28 = {}, []
for sname, (gal, val, tst) in NSPLITS.items():
    full = val_metrics28(list(TRAITS), gal, val)
    acc_S, acc_path = backward28("accuracy", gal, val, full); sec_S, sec_path = backward28("security", gal, val, full)
    rng = np.random.default_rng(7)
    subsets = {"all traits": list(TRAITS), "accuracy-selected": acc_S, "security-selected": sec_S,
               "Fisher top (same size as security)": fisher_top28(gal, len(sec_S))}
    for r in range(5): subsets[f"random (same size as security) #{r + 1}"] = sorted(rng.choice(TRAITS, len(sec_S), replace=False).tolist())
    SEL28[sname] = {k: [CF2_NAMES[t] for t in v] for k, v in subsets.items()}
    print(f"\n[{sname}] validation, all traits: GAR {full['GAR']:.1f} %, worst pair {full['worst']:.1f} %")
    for lab, path in [("accuracy rule", acc_path), ("security rule", sec_path)]:
        print(f"  {lab}: " + " -> ".join(f"{len(p)} traits (GAR {v['GAR']:.1f}, worst {v['worst']:.1f})" for p, v in path))
    for vname, cols in subsets.items():
        for fi, (new, strangers) in enumerate(NFOLDS):
            try:
                known = [k for k in keys(gal) if k[0] not in set(new) | set(strangers)]
                m = MV(known, N28, k_dirs=min(3, max(0, len(cols) - 2)), cols=cols); cal = n_calibrate(m, val, stride=STR28)
                for h in new: m.enroll(h)
                R = n_roles(m, gal, new, strangers); yt, St, Dt = m.run(tst); A = (St >= cal["TH"]) & (Dt <= cal["RAD"])
                M = n_pair_matrix(yt, A)[:, R["reg"]]
                row = dict(split=sname, variant=vname, fold=fi, traits=len(cols), worst_pair=100 * np.nanmax(M))
                for g, pairs in n_groups(R): row[g] = n_rate(yt, A, pairs)
                rows28.append(row)
            except Exception as e:
                print("E28", sname, vname, fi, "skipped:", repr(e)[:100])
    print(f"E28 {sname} done")
E28 = pd.DataFrame(rows28); E28.to_csv(os.path.join(N_OUT, "E28_security_constrained_shrinking.csv"), index=False)
pd.Series({f"{s} | {k}": ", ".join(v) for s, d_ in SEL28.items() for k, v in d_.items()}).to_csv(os.path.join(N_OUT, "E28_selected_traits.csv"))
print("\nselected traits:"); [print(f"  {s} | {k}: {', '.join(v)}") for s, d_ in SEL28.items() for k, v in d_.items() if not k.startswith("random")]
G28 = ["traits", "GAR known radios", "GAR new radios", "stranger -> any radio", "stranger -> closest radio", "look-alike -> new radio", "worst_pair"]
T28 = E28.assign(variant=E28.variant.str.replace(r" #\d+$", "", regex=True)).groupby(["split", "variant"], sort=False)[G28].mean().round(2)
print("\n=== E28. Test, open set, development data, 256 frames, mean over folds (%; worst_pair = most-accepted attacker-target pair) ==="); display(T28)
q28 = lambda s, v, c: float(T28.loc[(s, v), c])
PASS28 = all(q28(s, "security-selected", "worst_pair") < q28(s, "accuracy-selected", "worst_pair")
             and q28(s, "security-selected", "GAR new radios") >= q28(s, "accuracy-selected", "GAR new radios") - 2 for s in NSPLITS)
print("PASS (security rule gives a lower worst pair than the accuracy rule at a similar GAR, both splits):", PASS28)
