"""E1b. SAME LIFECYCLE + A DISTANCE GATE (Mahalanobis, same frozen LDA) TO FLAG UNKNOWN RADIOS

Stage E1b of the ORACLE authentication pipeline (stage 36 of 82 in run order).
Source: notebook cell(s) 48. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== E1b. SAME LIFECYCLE + A DISTANCE GATE (Mahalanobis, same frozen LDA) TO FLAG UNKNOWN RADIOS =====================
# Accept claim j only if  proba_j >= tau  AND  Mahalanobis distance to radio j's mean <= delta.
# delta: 99 % of genuine windows at 38 ft (known radios only) are within it -> no stranger data used to set it. Frozen at enrollment.
def score_d(m, ds):
    Y, S, D = [], [], []; cls = sorted(m.mu); M = np.stack([m.mu[c] for c in cls])
    for k in keys(ds):
        Q = feats(k, repS, nS)
        if not len(Q): continue
        Z = m.sc.transform(Q); df = Z[:, None] - M[None]; d = np.einsum("nci,ij,ncj->nc", df, m.P, df)
        dd = np.full((len(Q), len(SER)), np.inf); dd[:, cls] = d
        S.append(m.proba(Q)); D.append(dd); Y.append(np.full(len(Q), S2I[k[0]]))
    return np.concatenate(Y), np.concatenate(S), np.concatenate(D)
R2 = []
for h in tqdm(SER, desc="new radio"):
    hi = S2I[h]; base = Frozen([k for k in keys(D_GAL) if k[0] != h])
    yv, _, Dv = score_d(base, D_VAL); kv = yv != hi; delta = np.quantile(Dv[kv][np.arange(kv.sum()), yv[kv]], 0.99)
    yt, S0, D0 = score_d(base, D_TEST); i = np.arange(len(yt)); old = yt != hi; oc = np.arange(len(SER)) != hi
    for far in [0.01, 0.001]:
        t = tau_for(base, far, skip=hi); P0_ = S0 >= t; G0 = P0_ & (D0 <= delta); mk = np.ones_like(G0, bool); mk[i, yt] = False
        row = dict(target=f"{far*100:g} % val FAR",
                   stranger_accepted_prob_only=P0_[~old].any(1).mean() * 100,
                   stranger_accepted_with_gate=G0[~old].any(1).mean() * 100,
                   stranger_flagged_unknown=(D0[~old].min(1) > delta).mean() * 100,
                   known_flagged_unknown=(D0[i, yt][old] > delta).mean() * 100,
                   existing_GAR_prob_only=P0_[i, yt][old].mean() * 100, existing_GAR_with_gate=G0[i, yt][old].mean() * 100,
                   existing_FAR_with_gate=G0[old][(mk & oc[None])[old]].mean() * 100)
        for bn in ["all 5 gallery distances, both runs", "one distance (26 ft), one run"]:
            m = copy.deepcopy(base).add(BUDGETS[bn](h)); _, St, Dt = score_d(m, D_TEST); G = (St >= t) & (Dt <= delta)
            tag = "all5" if bn.startswith("all") else "1rec"
            row[f"new_GAR_with_gate_{tag}"] = G[~old, hi].mean() * 100; row[f"attacks_on_new_with_gate_{tag}"] = G[old, hi].mean() * 100
        row["new_radio"] = h; R2.append(row)
E1b = pd.DataFrame(R2)
print("=== E1b. LIFECYCLE WITH THE DISTANCE GATE — S3 test, averaged over the 16 radios (%) ===")
print(E1b.groupby("target", sort=False).mean(numeric_only=True).round(2).T.to_string())
print("\nper radio @ 0.1 %:"); print(E1b[E1b.target == "0.1 % val FAR"][["new_radio", "stranger_accepted_prob_only", "stranger_accepted_with_gate", "stranger_flagged_unknown", "new_GAR_with_gate_all5"]].round(1).to_string(index=False))
E1b.to_csv(os.path.join(WORK, "E1b_lifecycle_gate.csv"))
