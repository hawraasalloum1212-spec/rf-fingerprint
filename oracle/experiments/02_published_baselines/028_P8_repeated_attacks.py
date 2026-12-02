"""P8. REPEATED ATTACKS and a "two consecutive acceptances" policy

Stage P8 of the ORACLE authentication pipeline (stage 28 of 82 in run order).
Source: notebook cell(s) 39. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== P8. REPEATED ATTACKS and a "two consecutive acceptances" policy =====================
# (a) per-attempt FAR p -> chance of at least one success in N independent attempts, 1 - (1 - p)^N, for the pooled FAR and for
#     the worst pairs, with the 95 % Clopper-Pearson UPPER bound of p (few attempts per pair -> wide).
# (b) the independence assumption is checked on real data: attempts inside one recording are consecutive decisions. If two
#     consecutive acceptances are required, genuine users pay GAR_2 and impostors succeed with FAR_2; independence predicts p^2.
# Baseline A1/A2 rule, S3 test, 1 % validation FAR threshold.
def cp_upper(k, n, a=0.05): return 1.0 if k >= n else _beta.ppf(1 - a / 2, k + 1, n - k)
yt, St, Rt = scores_m(BASE, "S3", D_TEST); tau = TAUS[(BASE["name"], "S3", "1 % val FAR")]; A = St >= tau
gs, im = gen_imp(yt, St); p_all = (im >= tau).mean(); acc, att = pair_counts(yt, A)
top = sorted([(acc[a, c] / max(att[a], 1), a, c) for a in range(len(SER)) for c in range(len(SER)) if a != c and acc[a, c] > 0], reverse=True)[:5]
rows8 = [dict(attacker="any (pooled FAR)", p=p_all, p_upper=cp_upper(int((im >= tau).sum()), len(im)), attempts=len(im))]
rows8 += [dict(attacker=f"{SER[a]} as {SER[c]}", p=r, p_upper=cp_upper(acc[a, c], att[a]), attempts=int(att[a])) for r, a, c in top]
R8 = pd.DataFrame(rows8).set_index("attacker")
for N in [1, 3, 10, 30, 100]:
    R8[f"N={N}"] = 100 * (1 - (1 - R8.p) ** N); R8[f"N={N} (upper)"] = 100 * (1 - (1 - R8.p_upper) ** N)
R8[["p", "p_upper"]] *= 100
print("=== P8a. CHANCE OF AT LEAST ONE SUCCESSFUL IMPERSONATION IN N ATTEMPTS (%, independence assumed) ===")
print(R8.round(2).to_string())
# (b) consecutive decisions inside the same recording
codes, uniq = pd.factorize(Rt); g1 = g2 = gtot = 0; i1 = i2 = itot = 0
for r in range(len(uniq)):
    idx = np.where(codes == r)[0]
    if len(idx) < 2: continue
    t = yt[idx[0]]
    for a_, b_ in zip(idx[:-1], idx[1:]):
        gtot += 1; g1 += A[a_, t]; g2 += A[a_, t] & A[b_, t]
        for c in range(len(SER)):
            if c == t: continue
            itot += 1; i1 += A[a_, c]; i2 += A[a_, c] & A[b_, c]
P8b = pd.DataFrame([dict(policy="1 acceptance", GAR=g1 / max(gtot, 1) * 100, FAR=i1 / max(itot, 1) * 100),
                    dict(policy="2 consecutive acceptances", GAR=g2 / max(gtot, 1) * 100, FAR=i2 / max(itot, 1) * 100),
                    dict(policy="2 consecutive, if independent (p^2)", GAR=(g1 / max(gtot, 1)) ** 2 * 100, FAR=(i1 / max(itot, 1)) ** 2 * 100)]).set_index("policy")
print(f"\n=== P8b. CONSECUTIVE-ACCEPTANCE POLICY (S3 test; {gtot} genuine and {itot} impostor consecutive pairs) ===")
print(P8b.round(4).to_string())
print("-> if the real FAR_2 is much larger than p^2, impostor successes come in runs (same recording): repeated attempts are not independent,\n"
      "   so a 2-in-a-row policy protects less than p^2 suggests, and P8a (which assumes independence) is only a rough guide.")
R8.to_csv(os.path.join(WORK, "P8_repeated_attacks.csv")); P8b.to_csv(os.path.join(WORK, "P8_consecutive.csv"))
