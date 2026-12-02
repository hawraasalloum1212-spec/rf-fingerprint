"""E3. DISTANCE-AWARE GATE: gate radius calibrated on held-out ENROLLED distances (no test data)

Stage E3 of the ORACLE authentication pipeline (stage 39 of 82 in run order).
Source: notebook cell(s) 51. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== E3. DISTANCE-AWARE GATE: gate radius calibrated on held-out ENROLLED distances (no test data) =====================
# Gate radius = q-quantile of genuine Mahalanobis distances measured where the model has NOT seen the distance:
#   (a) 38 ft (validation) with the full model, and (b) each interior gallery distance 14 / 26 / 50 ft, held out from a model built on the
#   other 4 gallery distances. 2 and 62 ft are edges of the range and are not used (test distances 8-56 ft lie inside it).
# Claim threshold unchanged (0.1 % val FAR at 38 ft). Same leave-one-radio-out unknown-device attack as E2.
assert "FrozenN" in globals(), "run E2 first"
CAL_D = [14, 26, 50]
R5 = []
for n_ in [256, 512]:
    for h in tqdm(SER, desc=f"{n_} packets"):
        hi = S2I[h]; oc = np.arange(len(SER)) != hi; m = FrozenN([k for k in keys(D_GAL) if k[0] != h], n_)
        yv, Sv, Dv = m.run(D_VAL); kv = yv != hi; yv, Sv, Dv = yv[kv], Sv[kv], Dv[kv]; iv = np.arange(len(yv))
        mkv = np.ones_like(Sv, bool); mkv[iv, yv] = False; mkv[:, hi] = False; tau = thr_for_far(Sv[mkv], 0.001)
        own38 = Dv[iv, yv]; ownC = [own38]
        for d in CAL_D:
            md = FrozenN([k for k in keys([x for x in D_GAL if x != d]) if k[0] != h], n_)
            yd, _, Dd = md.run([d]); kd = yd != hi
            if kd.any(): ownC.append(Dd[kd][np.arange(kd.sum()), yd[kd]])
        ownC = np.concatenate(ownC)
        yt, St, Dt = m.run(D_TEST); i = np.arange(len(yt)); kn = yt != hi; mk = np.ones_like(St, bool); mk[i, yt] = False
        for src, own in [("38 ft only (E2)", own38), ("held-out enrolled distances (new)", ownC)]:
            for q in [0.99, 0.995, 0.999]:
                A = (St >= tau) & (Dt <= np.quantile(own, q)); U = A[~kn][:, oc]
                R5.append(dict(packets=n_, gate_from=src, gate=f"{q*100:g} %", attacker=h, known_GAR=A[i, yt][kn].mean() * 100,
                               known_flagged_unknown=(Dt[i, yt][kn] > np.quantile(own, q)).mean() * 100,
                               insider_FAR=A[kn][(mk & oc[None])[kn]].mean() * 100, unknown_FAR=U.mean() * 100,
                               unknown_worst_target=U.mean(0).max() * 100))
E3 = pd.DataFrame(R5); g = E3.groupby(["packets", "gate_from", "gate"], sort=False)
T3_ = g[["known_GAR", "known_flagged_unknown", "insider_FAR", "unknown_FAR"]].mean()
T3_["worst_twin_accepted"] = g["unknown_worst_target"].max(); T3_["unknown_radios_fully_blocked"] = g["unknown_FAR"].apply(lambda s: int((s == 0).sum()))
print("=== E3. DISTANCE-AWARE GATE vs 38 ft GATE — 0.1 % val FAR, averaged over 16 attackers (%) ===")
print(T3_.round(2).to_string())
print("\nreference without any gate: 256 packets GAR 95.50 / unknown 4.92 % ; 512 packets GAR 97.54 / unknown 6.71 %")
print("\nper attacker, 512 packets, gate 99 % (38 ft vs held-out enrolled distances):")
print(E3[(E3.packets == 512) & (E3.gate == "99 %")].pivot_table(index="attacker", columns="gate_from", values="unknown_worst_target").round(0).to_string())
E3.to_csv(os.path.join(WORK, "E3_distance_aware_gate.csv"))
