"""E29. Competitor elimination: which traits does each radio need to rule out every other radio?

Instead of "which traits identify radio i best", ask "which traits ELIMINATE each competitor j of radio i". A trait
eliminates j if the two radios' means on that trait differ by at least KAPPA within-radio standard deviations at EVERY
enrollment distance (so the separation survives a change of distance). A greedy set cover then gives each radio its
smallest trait set S_i that eliminates all competitors; competitors no single trait eliminates are listed (the pairs that
need more evidence). Authentication with S_i (claim accepted if, on S_i, the window is inside radio i's 99 % gate and
closer to i than to every other radio) is compared with the full system at the never-enrolled distances.
All 16 radios registered (closed set, insiders), 256 frames, thresholds from validation, development data.
PASS BAR (fixed before running): the per-radio sets use fewer traits on average AND keep the insider worst pair no worse
than the full system (k = 0, same estimator), in BOTH splits.
"""
assert "MV" in globals() and TRAITS is not None, "run N0 first"
N29, STR29, KAPPA29 = 256, 32, 3.0
rows29, covers29 = [], []
for sname, (gal, val, tst) in NSPLITS.items():
    base = MV(keys(gal), N29, k_dirs=0); mean_ = defaultdict(list); resid = []
    for k in keys(gal):
        g = base.F(k, N29, STR29)
        if not len(g): continue
        Z = base.sc.transform(g); mean_[(k[0], k[1])].append(Z.mean(0)); resid.append(Z - Z.mean(0))
    sd = np.concatenate(resid).std(0) + 1e-12; mean_ = {key: np.mean(v, 0) for key, v in mean_.items()}
    radios = sorted({k[0] for k in keys(gal)}); S_i, uncov = {}, {}
    for i in radios:
        elim = {}
        for j in radios:
            if j == i: continue
            ds = [d for d in gal if (i, d) in mean_ and (j, d) in mean_]
            sep = np.min([np.abs(mean_[(i, d)] - mean_[(j, d)]) / sd for d in ds], 0)
            elim[j] = {t for t in TRAITS if sep[t] >= KAPPA29}
        todo, chosen = {j for j in elim if elim[j]}, []
        while todo:
            t = max(TRAITS, key=lambda t_: sum(t_ in elim[j] for j in todo))
            chosen.append(t); todo = {j for j in todo if t not in elim[j]}
        S_i[i], uncov[i] = sorted(chosen) or [TRAITS[0]], [j for j in elim if not elim[j]]
        covers29.append(dict(split=sname, radio=i, n_traits=len(S_i[i]), traits=", ".join(CF2_NAMES[t] for t in S_i[i]),
                             not_eliminated_by_any_single_trait=", ".join(uncov[i])))
    # authentication: per-radio trait sets vs the full trait set
    full0 = MV(keys(gal), N29, k_dirs=0); calF = n_calibrate(full0, val, stride=STR29)
    yt, St, Dt = full0.run(tst); ACC = {"all traits (k = 0, same estimator)": (St >= calF["TH"]) & (Dt <= calF["RAD"])}
    full3 = MV(keys(gal), N29, k_dirs=3); cal3 = n_calibrate(full3, val, stride=STR29); y3, S3, D3 = full3.run(tst)
    assert (y3 == yt).all(); ACC["final system (all traits, k = 3)"] = (S3 >= cal3["TH"]) & (D3 <= cal3["RAD"])
    for vname, fallback in [("per-radio sets (competitor elimination)", False), ("per-radio sets, all traits where a competitor is not eliminated", True)]:
        A = np.zeros_like(ACC["all traits (k = 0, same estimator)"])
        used = []
        for i in radios:
            cols = list(TRAITS) if (fallback and uncov[i]) else S_i[i]; used.append(len(cols))
            mi = MV(keys(gal), N29, k_dirs=0, cols=cols)
            yv, Sv, Dv = mi.run(val, stride=STR29); ci = S2I[i]; rad = np.quantile(Dv[yv == ci, ci], 0.99)
            yi, Si, Di = mi.run(tst); assert (yi == yt).all()
            A[:, ci] = (Di[:, ci] <= rad) & (Di.argmin(1) == ci)
        ACC[vname] = A; covers29.append(dict(split=sname, radio=f"MEAN ({vname})", n_traits=float(np.mean(used))))
    for vname, A in ACC.items():
        if A is None: continue
        iv = np.arange(len(yt)); mk = np.ones_like(A, bool); mk[iv, yt] = False; M = n_pair_matrix(yt, A)
        rows29.append(dict(split=sname, variant=vname, GAR=100 * A[iv, yt].mean(), insider_FAR=100 * A[mk].mean(), worst_pair=100 * np.nanmax(M)))
    print(f"E29 {sname} done")
C29, E29 = pd.DataFrame(covers29), pd.DataFrame(rows29)
C29.to_csv(os.path.join(N_OUT, "E29_trait_covers.csv"), index=False); E29.to_csv(os.path.join(N_OUT, "E29_competitor_elimination.csv"), index=False)
print("\n=== E29 (a). Each radio's smallest trait set that eliminates every competitor (KAPPA = 3 sd at every enrollment distance) ===")
display(C29.fillna(""))
print("\n=== E29 (b). Authentication at the never-enrolled distances, 16 registered radios (insiders), 256 frames (%) ==="); display(E29.round(2))
g29 = lambda s, v, c: float(E29[(E29.split == s) & (E29.variant == v)][c].iloc[0])
mt = lambda s: float(C29[(C29.split == s) & (C29.radio == "MEAN (per-radio sets (competitor elimination))")].n_traits.iloc[0])
PASS29 = all(mt(s) < len(TRAITS) and g29(s, "per-radio sets (competitor elimination)", "worst_pair") <= g29(s, "all traits (k = 0, same estimator)", "worst_pair") for s in NSPLITS)
print("PASS (fewer traits per radio with a worst pair no worse than all traits, both splits):", PASS29)
