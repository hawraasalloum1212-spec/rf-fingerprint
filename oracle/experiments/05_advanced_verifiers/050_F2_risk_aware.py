"""F2. RISK-AWARE AUTHENTICATION: stricter treatment only for identities that have a close look-alike

Stage F2 of the ORACLE authentication pipeline (stage 50 of 82 in run order).
Source: notebook cell(s) 66. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== F2. RISK-AWARE AUTHENTICATION: stricter treatment only for identities that have a close look-alike =====================
# At enrollment (no test data, no unknown attacker), each registered identity gets a risk score = how close its nearest REGISTERED
# neighbour is (Mahalanobis distance between enrolled fingerprints). The K riskiest identities get a stricter policy:
#   "step-up"      : fingerprint alone never grants access to them (always a second factor)
#   "strict gate"  : their gate radius is tightened (90 % instead of 99 % of genuine validation windows)
# Everyone else keeps the normal rule. Base model = "both together" (E9/E10). Compared with a UNIFORM policy at the SAME direct GAR.
# Also reported: how often the unknown attacker's true closest identity was among the K flagged ones (does enrollment risk predict it?).
assert "M10" in globals(), "run E10 (v2) first"
SPLITS = {"paper split": ([2, 14, 26, 50, 62], [38], [8, 20, 32, 44, 56]), "confirmation split": ([8, 26, 44, 62], [32], [14, 20, 38, 50, 56])}
QS = [0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999, 0.9999, None]
a58, a79 = S2I["3123D58"], S2I["3123D79"]; TWIN_OF = {a58: a79, a79: a58}; R2_ = []
def summary(A, yt, kn, oc, nn1, hi, policy, extra=None):
    i = np.arange(len(yt)); Ah = A[~kn]
    d = dict(policy=policy, direct_GAR=A[i, yt][kn].mean() * 100, unknown_FAR=Ah[:, oc].mean() * 100, lookalike_closest1=Ah[:, nn1].mean() * 100,
             twin=Ah[:, TWIN_OF[hi]].mean() * 100 if hi in TWIN_OF else np.nan)
    d.update(extra or {}); return d
for sname, (gal, val, tst) in SPLITS.items():
    for n_ in [256, 512]:
        for h in tqdm(SER, desc=f"F2 {sname[:5]} | {n_}", leave=False):
            hi = S2I[h]; oc = np.arange(len(SER)) != hi; enr = [k for k in keys(gal) if k[0] != h]
            try:
                ref = M10(enr, n_, False); Gh = [g for g in (feats(k, repS, n_, max(1, n_ // 8)) for k in keys(gal) if k[0] == h) if len(g)]
                zh = ref.sc.transform(np.concatenate(Gh)).mean(0); m = M10(enr, n_, True); yv, Sv, Dv = m.run(val); yt, St, Dt = m.run(tst)
            except ValueError: continue
            dist = {c: float((zh - ref.a[c]) @ ref.P @ (zh - ref.a[c])) for c in ref.cls}; nn1 = min(dist, key=dist.get)       # labelling only
            near = {c: min(float((m.a[c] - m.a[o]) @ m.P @ (m.a[c] - m.a[o])) for o in m.cls if o != c) for c in m.cls}         # enrollment only
            rank = sorted(m.cls, key=near.get)
            kv = yv != hi; yv, Sv, Dv = yv[kv], Sv[kv], Dv[kv]; iv = np.arange(len(yv))
            mkv = np.ones_like(Sv, bool); mkv[iv, yv] = False; mkv[:, hi] = False; tau = thr_for_far(Sv[mkv], 0.001)
            if tau <= 0: tau = np.nextafter(0, 1)
            own = Dv[iv, yv]; kn = yt != hi
            if not (~kn).any() or not kn.any(): continue
            for q in QS:                                                                                             # uniform policy curve
                A = (St >= tau) & (Dt <= (np.inf if q is None else np.quantile(own, q)))
                R2_.append(dict(split=sname, packets=n_, attacker=h, **summary(A, yt, kn, oc, nn1, hi, "uniform", dict(gate="no gate" if q is None else f"{q*100:g} %"))))
            r99, r90 = np.quantile(own, 0.99), np.quantile(own, 0.90)
            for K in [2, 4]:
                risky = np.zeros(len(SER), bool); risky[rank[:K]] = True; base = (St >= tau) & (Dt <= r99)
                hit = dict(K=K, attacker_target_flagged=float(nn1 in rank[:K]) * 100, stepup_workload=risky[yt[kn]].mean() * 100)
                R2_.append(dict(split=sname, packets=n_, attacker=h, **summary(base & ~risky[None], yt, kn, oc, nn1, hi, f"step-up for top-{K} risky", hit)))
                R2_.append(dict(split=sname, packets=n_, attacker=h, **summary(base & (~risky[None] | (Dt <= r90)), yt, kn, oc, nn1, hi, f"strict gate for top-{K} risky", hit)))
F2 = pd.DataFrame(R2_)
print("=== F2. RISK-AWARE POLICIES vs UNIFORM POLICY AT THE SAME DIRECT GAR — 'both together', averaged over 16 unknown attackers (%) ===")
rows = []
for (sn, n_), d in F2.groupby(["split", "packets"], sort=False):
    u = d[d.policy == "uniform"].groupby("gate")[["direct_GAR", "unknown_FAR", "lookalike_closest1", "twin"]].mean().sort_values("direct_GAR")
    rows.append(dict(split=sn, packets=n_, policy="uniform, gate 99 %", **u.loc["99 %"].to_dict()))
    for pol, p in d[d.policy != "uniform"].groupby("policy", sort=False):
        mm = p[["direct_GAR", "unknown_FAR", "lookalike_closest1", "twin", "attacker_target_flagged", "stepup_workload"]].mean(); g = mm.direct_GAR
        ok = u.direct_GAR.min() <= g <= u.direct_GAR.max()
        rows.append(dict(split=sn, packets=n_, policy=pol, **mm.to_dict(),
                         uniform_unknown_FAR_same_GAR=np.interp(g, u.direct_GAR, u.unknown_FAR) if ok else np.nan,
                         uniform_lookalike1_same_GAR=np.interp(g, u.direct_GAR, u.lookalike_closest1) if ok else np.nan,
                         uniform_twin_same_GAR=np.interp(g, u.direct_GAR, u.twin) if ok else np.nan))
T2_ = pd.DataFrame(rows).set_index(["split", "packets", "policy"])
print(T2_.round(2).to_string())
print("-> risk-aware wins if unknown_FAR / lookalike_closest1 / twin are LOWER than the 'uniform_..._same_GAR' columns of the same row.")
print("-> 'attacker_target_flagged' = % of unknown attackers whose closest identity was flagged as risky at enrollment (does risk predict the attack?)")
F2.to_csv(os.path.join(WORK, "F2_risk_aware.csv"))
