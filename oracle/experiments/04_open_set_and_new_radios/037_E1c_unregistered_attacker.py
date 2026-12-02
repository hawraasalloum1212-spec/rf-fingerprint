"""E1c. UNREGISTERED RADIO AS AN ATTACKER — per-claim FAR (comparable to the paper's FAR), 0.1 % target

Stage E1c of the ORACLE authentication pipeline (stage 37 of 82 in run order).
Source: notebook cell(s) 49. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== E1c. UNREGISTERED RADIO AS AN ATTACKER — per-claim FAR (comparable to the paper's FAR), 0.1 % target =====================
R3 = []
for h in tqdm(SER, desc="unregistered radio"):
    hi = S2I[h]; base = Frozen([k for k in keys(D_GAL) if k[0] != h])
    yv, _, Dv = score_d(base, D_VAL); kv = yv != hi; delta = np.quantile(Dv[kv][np.arange(kv.sum()), yv[kv]], 0.99)
    yt, S0, D0 = score_d(base, D_TEST); st = yt == hi; oc = np.arange(len(SER)) != hi; t = tau_for(base, 0.001, skip=hi)
    P = (S0 >= t)[st][:, oc]; G = ((S0 >= t) & (D0 <= delta))[st][:, oc]; j = int(np.argmax(P.mean(0)))
    R3.append(dict(unregistered_radio=h, FAR_per_claim=P.mean() * 100, FAR_per_claim_with_gate=G.mean() * 100,
                   easiest_target=np.array(SER)[oc][j], accepted_as_easiest_target=P[:, j].mean() * 100,
                   accepted_as_easiest_target_with_gate=G[:, j].mean() * 100))
E1c = pd.DataFrame(R3)
print(E1c.round(2).to_string(index=False))
print(f"\naverage per-claim FAR of an unregistered radio: {E1c.FAR_per_claim.mean():.2f} % (prob only) | {E1c.FAR_per_claim_with_gate.mean():.2f} % (with gate)"
      f"   vs registered impostor FAR at 0.1 % target: ~0.11 %")
E1c.to_csv(os.path.join(WORK, "E1c_unregistered_attacker.csv"))
