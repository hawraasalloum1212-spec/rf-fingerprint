"""E4. TWO-BRANCH SYSTEM: router "is this a registered radio?" -> insider branch or unknown branch

Stage E4 of the ORACLE authentication pipeline (stage 40 of 82 in run order).
Source: notebook cell(s) 52. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== E4. TWO-BRANCH SYSTEM: router "is this a registered radio?" -> insider branch or unknown branch =====================
# Router: signal is "registered" if it is within the radius (99 % of genuine 38 ft windows) of ANY registered radio's fingerprint.
#   registered -> insider branch: the paper's rule (LDA probability >= 0.1 % val-FAR threshold) decides the claim.
#   unknown    -> unknown branch: not accepted by the fingerprint (guest access / password / reject, as the policy says).
# Leave-one-radio-out: the removed radio is the unknown attacker; the 15 others are registered (and act as insiders too).
assert "FrozenN" in globals(), "run E2 first"
R6 = []
for n_ in [256, 512]:
    for h in tqdm(SER, desc=f"{n_} packets"):
        hi = S2I[h]; oc = np.arange(len(SER)) != hi; m = FrozenN([k for k in keys(D_GAL) if k[0] != h], n_)
        yv, Sv, Dv = m.run(D_VAL); kv = yv != hi; yv, Sv, Dv = yv[kv], Sv[kv], Dv[kv]; iv = np.arange(len(yv))
        mkv = np.ones_like(Sv, bool); mkv[iv, yv] = False; mkv[:, hi] = False; tau = thr_for_far(Sv[mkv], 0.001)
        r = np.quantile(Dv[iv, yv], 0.99)
        yt, St, Dt = m.run(D_TEST); i = np.arange(len(yt)); kn = yt != hi; mk = np.ones_like(St, bool); mk[i, yt] = False
        reg = Dt.min(1) <= r                                                  # router decision per signal
        A = (St >= tau) & reg[:, None]                                        # only the insider branch can accept
        R6.append(dict(packets=n_, attacker=h,
                       router_registered_correct=reg[kn].mean() * 100, router_unknown_correct=(~reg[~kn]).mean() * 100,
                       known_GAR=A[i, yt][kn].mean() * 100, known_sent_to_unknown_branch=(~reg[kn]).mean() * 100,
                       insider_FAR=A[kn][(mk & oc[None])[kn]].mean() * 100,
                       unknown_FAR=A[~kn][:, oc].mean() * 100, unknown_worst_target=A[~kn][:, oc].mean(0).max() * 100))
E4 = pd.DataFrame(R6); g = E4.groupby("packets")
T4 = g[["router_registered_correct", "router_unknown_correct", "known_GAR", "known_sent_to_unknown_branch", "insider_FAR", "unknown_FAR"]].mean()
T4["router_accuracy_balanced"] = (T4.router_registered_correct + T4.router_unknown_correct) / 2
T4["worst_twin_accepted"] = g["unknown_worst_target"].max(); T4["unknown_radios_fully_blocked"] = g["unknown_FAR"].apply(lambda s: int((s == 0).sum()))
print("=== E4. TWO-BRANCH SYSTEM — router accuracy and end-to-end results, 0.1 % val FAR, averaged over 16 unknown attackers (%) ===")
print(T4.round(2).T.to_string())
print("\nper unknown radio (router detected it as unknown, %):")
print(E4.pivot_table(index="attacker", columns="packets", values="router_unknown_correct").round(0).to_string())
E4.to_csv(os.path.join(WORK, "E4_two_branch.csv"))
