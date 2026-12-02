"""E32. Spoofing: at which trait stage is each kind of copy caught, and do per-group gates stop copies better?

Spoofers (strangers that shift their traits toward the target's averages, learned by listening at the enrollment
distances, as in E13) are passed through the progressive stages of E30. Copy levels: none | CFO | IQ + LO | CFO + IQ + LO |
all traits. Shifting every frame shifts the window by the same amount, so each copy is applied to the stranger's real test
windows (it keeps its own noise). Two questions:
 (a) STAGES: share of each copy level already rejected (with certainty) after each stage. Shows which trait catches it,
     and what a timing side channel would reveal to the attacker.
 (b) PER-GROUP GATES: instead of one distance gate on all traits, every trait group (CFO, LO, IQ, drift) gets its own gate
     (its distance with its own covariance block). A copy that matches most groups but misses one is diluted in the full
     distance, but stands out in that group. Compared with the full gate at the SAME genuine acceptance (both swept).
Model: all traits, no drift removal (k = 0) so the trait groups stay separate. Open set, never-enrolled distances,
development data, 256 frames, thresholds from validation.
PASS BAR (fixed before running), for (b): at the same genuine acceptance (GAR >= 90 % and >= 85 %), per-group gates accept
fewer CFO + IQ + LO copies than the full gate, in BOTH splits.
"""
assert "MV" in globals() and TRAITS is not None, "run N0 first"
N32 = 256; nm32 = {n: i for i, n in enumerate(CF2_NAMES)}
grp = lambda names: [nm32[n] for n in names if n in nm32 and nm32[n] in TRAITS]
GROUPS32 = {"CFO": grp(["cfo_cp_khz", "cfo_fine_khz"]), "LO": grp(["lo_leak_re", "lo_leak_im"]),
            "IQ": grp(["iq_ratio_re", "iq_ratio_im", "iq_ratio_abs"]), "drift": grp(["clock_drift", "phase_noise", "pilot_amp_drift"])}
COPY32 = {"no copy": [], "CFO": GROUPS32["CFO"], "IQ + LO": GROUPS32["IQ"] + GROUPS32["LO"],
          "CFO + IQ + LO": GROUPS32["CFO"] + GROUPS32["IQ"] + GROUPS32["LO"], "all traits": list(TRAITS)}
STAGE32 = [("1 CFO", GROUPS32["CFO"]), ("2 + LO", GROUPS32["CFO"] + GROUPS32["LO"]),
           ("3 + IQ", GROUPS32["CFO"] + GROUPS32["LO"] + GROUPS32["IQ"]), ("4 all", list(TRAITS))]
QS32 = [1.0, 0.99999, 0.9999, 0.9995, 0.999, 0.995, 0.99, 0.98, 0.97, 0.95, 0.92, 0.90, 0.85, 0.80]
def gd32(m, Z, c, cols):
    """distance of windows Z to radio c on the trait columns `cols`, with that block of the covariance"""
    df = Z[:, cols] - m.a[c][cols]; return np.einsum("ni,ij,nj->n", df, np.linalg.inv(m.C[np.ix_(cols, cols)]), df)
stage_rows, sweep_rows = [], []
for sname, (gal, val, tst) in NSPLITS.items():
    for fi, (new, strangers) in enumerate(NFOLDS):
        try:
            known = [k for k in keys(gal) if k[0] not in set(new) | set(strangers)]
            m = MV(known, N32, k_dirs=0); cal = n_calibrate(m, val, stride=32)
            yv, Sv, Dv = cal["y"], cal["S"], cal["D"]; iv = np.arange(len(yv))
            Zv = np.concatenate([m.project(k, stride=32) for k in keys(val) if S2I[k[0]] in m.cls and len(m.project(k, stride=32))])
            yv2 = np.concatenate([np.full(len(m.project(k, stride=32)), S2I[k[0]]) for k in keys(val) if S2I[k[0]] in m.cls and len(m.project(k, stride=32))])
            GV = {g: np.array([gd32(m, Zv[i:i + 1], yv2[i], cols)[0] for i in range(len(yv2))]) for g, cols in GROUPS32.items()}
            for h in new: m.enroll(h)
            R = n_roles(m, gal, new, strangers); reg = R["reg"]
            # genuine test windows
            Zt, yt = [], []
            for k in keys(tst):
                if S2I[k[0]] in reg:
                    Z = m.project(k)
                    if len(Z): Zt.append(Z); yt.append(np.full(len(Z), S2I[k[0]]))
            Zt, yt = np.concatenate(Zt), np.concatenate(yt)
            def decide(Z, c):
                """posterior, full distance and every group distance of windows Z claiming radio c"""
                S, D = m.score(Z); return S[:, c], D[:, c], {g: gd32(m, Z, c, cols) for g, cols in GROUPS32.items()}
            gen = [decide(Zt[yt == c], c) for c in reg if (yt == c).any()]
            # spoof windows: each stranger copies each registered target
            spoof = {lv: [] for lv in COPY32}
            for h in strangers:
                hm = m.class_mean_of(h, gal)
                if hm is None: continue
                Zh = np.concatenate([m.project(k) for k in keys(tst) if k[0] == h and len(m.project(k))])
                for c in reg:
                    for lv, cols in COPY32.items():
                        Zs = Zh.copy()
                        if cols: Zs[:, cols] += (m.a[c] - hm)[cols]
                        spoof[lv].append((c, Zs, decide(Zs, c)))
            # (a) stages: share rejected with certainty after each stage (gate radius of the full rule)
            for lv, L in spoof.items():
                for si, (sn, cols) in enumerate(STAGE32[:-1]):
                    v = [np.mean(gd32(m, Zs, c, cols) > cal["RAD"]) for c, Zs, _ in L]
                    stage_rows.append(dict(split=sname, fold=fi, copied=lv, stage=sn, rejected=100 * float(np.mean(v))))
            # (b) full gate vs per-group gates, swept
            for q in QS32:
                RADq = float(np.quantile(Dv[iv, yv], q)); RG = {g: float(np.quantile(GV[g], q)) for g in GROUPS32}
                rules = {"full gate": lambda p, d, gd: (p >= cal["TH"]) & (d <= RADq),
                         "per-group gates": lambda p, d, gd: (p >= cal["TH"]) & np.all([gd[g] <= RG[g] for g in GROUPS32], 0)}
                for rn, rule in rules.items():
                    row = dict(split=sname, fold=fi, rule=rn, q=q, GAR=100 * float(np.mean(np.concatenate([rule(*x) for x in gen]))))
                    for lv, L in spoof.items(): row[lv] = 100 * float(np.mean(np.concatenate([rule(*x) for _, _, x in L])))
                    sweep_rows.append(row)
        except Exception as e:
            print("E32", sname, fi, "skipped:", repr(e)[:120])
    print(f"E32 {sname} done")
E32a, E32b = pd.DataFrame(stage_rows), pd.DataFrame(sweep_rows)
E32a.to_csv(os.path.join(N_OUT, "E32_spoof_stages.csv"), index=False); E32b.to_csv(os.path.join(N_OUT, "E32_group_gates_sweep.csv"), index=False)
print("\n=== E32 (a). Spoof claims already REJECTED with certainty after each stage, cumulative (%), mean over folds ===")
display(E32a.groupby(["split", "copied", "stage"], sort=False).rejected.mean().unstack("stage").round(1))
LV = list(COPY32)
avg = E32b.groupby(["split", "rule", "q"], sort=False)[["GAR"] + LV].mean().reset_index()
print("\n=== E32 (b). Spoof acceptance (%) at the usual gate (99 %) ==="); display(avg[avg.q == 0.99].set_index(["split", "rule"])[["GAR"] + LV].round(2))
print("\n=== E32 (b). SAME GAR: lowest acceptance of each copy level among settings reaching the GAR ===")
out = []
for sname in NSPLITS:
    for target in (95.0, 90.0, 85.0):
        for rn in ["full gate", "per-group gates"]:
            d_ = avg[(avg.split == sname) & (avg.rule == rn) & (avg.GAR >= target)]
            out.append(dict(split=sname, GAR_at_least=target, rule=rn, **{lv: (round(float(d_[lv].min()), 2) if len(d_) else np.nan) for lv in LV}))
B32 = pd.DataFrame(out).set_index(["split", "GAR_at_least", "rule"]); display(B32)
c32 = lambda s_, t, r: B32.loc[(s_, t, r), "CFO + IQ + LO"]
PASS32 = all(c32(s_, t, "per-group gates") < c32(s_, t, "full gate") for s_ in NSPLITS for t in (90.0, 85.0))
print("PASS (per-group gates accept fewer CFO + IQ + LO copies at GAR >= 90 % and >= 85 %, both splits):", PASS32)
