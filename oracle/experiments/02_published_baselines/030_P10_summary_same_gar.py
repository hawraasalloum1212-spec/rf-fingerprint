"""P10. SUMMARY — every method vs the baseline, at the SAME validation GAR

Stage P10 of the ORACLE authentication pipeline (stage 30 of 82 in run order).
Source: notebook cell(s) 41. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== P10. SUMMARY — every method vs the baseline, at the SAME validation GAR =====================
# Rule fixed in advance: a method counts as a security improvement only if, at the baseline's validation GAR,
#   its test FAR is lower with a paired 95 % CI (resampling whole recordings) entirely below 0, its test GAR is not more than
#   1 point lower, and the same holds in S2 (it must not break another scenario). Transductive methods (P6) are listed separately.
def paired(nameA, nameB, scen, op="baseline's val GAR", nb=4000):
    yt, SA, Rt = scores_m(METHODS[nameA], scen, [62] if scen == "S3b" else D_TEST); _, SB, RB = scores_m(METHODS[nameB], scen, [62] if scen == "S3b" else D_TEST)
    assert (Rt == RB).all(), "different test decisions"
    AA, AB = SA >= TAUS[(nameA, scen, op)], SB >= TAUS[(nameB, scen, op)]; i = np.arange(len(yt)); mk = np.ones_like(AA, bool); mk[i, yt] = False
    codes, uniq = pd.factorize(Rt); B = np.random.default_rng(0).integers(0, len(uniq), (nb, len(uniq)))
    def rr(A_):
        g = np.bincount(codes, A_[i, yt].astype(float)); gn = np.bincount(codes); f = np.bincount(codes, (A_ & mk).sum(1)); fn = np.bincount(codes, mk.sum(1))
        return g[B].sum(1) / gn[B].sum(1) * 100, f[B].sum(1) / fn[B].sum(1) * 100
    gA, fA = rr(AA); gB, fB = rr(AB)
    return np.percentile(gA - gB, [2.5, 97.5]), np.percentile(fA - fB, [2.5, 97.5])
names = [m for m in METHODS if not m.startswith("_") and m != BASE["name"]]
SUM = []
for nm in names:
    for sc_ in ["S1", "S2", "S3", "S3b"]:
        try: (g_lo, g_hi), (f_lo, f_hi) = paired(nm, BASE["name"], sc_)
        except Exception: continue
        r = [x for x in ALLP if x["method"] == nm and x["scenario"] == SCEN_P[sc_] and x["operating_point"] == "baseline's val GAR"]
        b = [x for x in ALLP if x["method"] == BASE["name"] and x["scenario"] == SCEN_P[sc_] and x["operating_point"] == "baseline's val GAR"]
        if not r or not b: continue
        r, b = r[0], b[0]
        SUM.append(dict(method=nm, scenario=SCEN_P[sc_], GAR=r["GAR"], dGAR=r["GAR"] - b["GAR"], dGAR_CI=f"{g_lo:+.2f} to {g_hi:+.2f}", FAR=r["FAR"],
                        dFAR=r["FAR"] - b["FAR"], dFAR_CI=f"{f_lo:+.3f} to {f_hi:+.3f}", worst_pair=r["worst_pair_FAR"], base_worst_pair=b["worst_pair_FAR"],
                        pairs=r["pairs_accepted"], base_pairs=b["pairs_accepted"], FAR_lower_sig=f_hi < 0, GAR_ok=r["GAR"] - b["GAR"] >= -1.0))
SUM = pd.DataFrame(SUM)
print("=== P10. EVERY METHOD vs BASELINE at the baseline's validation GAR — test, paired 95 % CI over recordings (%) ===")
print(SUM.set_index(["method", "scenario"]).round(3).to_string())
verdict = {}
for nm in SUM.method.unique():
    s3 = SUM[(SUM.method == nm) & (SUM.scenario == SCEN_P["S3"])]; s2 = SUM[(SUM.method == nm) & (SUM.scenario == SCEN_P["S2"])]
    ok3 = len(s3) and bool(s3.FAR_lower_sig.iloc[0] and s3.GAR_ok.iloc[0]); ok2 = (not len(s2)) or bool(s2.GAR_ok.iloc[0] and s2.dFAR.iloc[0] <= 0)
    verdict[nm] = "IMPROVEMENT (S3 FAR lower, significant; GAR kept; S2 not worse)" if ok3 and ok2 else ("S3 better but breaks S2" if ok3 else "no demonstrated improvement")
print("\n=== P10. VERDICT (rule fixed in advance) ===")
for k_, v in verdict.items(): print(f"  {k_}: {v}")
print("\n=== P10. PER-DISTANCE (S3 8-56 ft and S3b 62 ft), 1 % validation FAR (%) ===")
PD = pd.DataFrame(PERD); print(PD.pivot_table(index="method", columns="distance", values=["GAR", "FAR", "worst_pair_FAR"], sort=False).round(2).to_string())
print("\n=== P10. WORST-PAIR UNCERTAINTY (P9) — baseline and the methods judged an improvement ===")
U = [worst_pair_uncertainty(BASE["name"])] + [worst_pair_uncertainty(k_) for k_, v in verdict.items() if v.startswith("IMPROVEMENT")]
print(pd.DataFrame(U).set_index("method").round(2).to_string())
SUM.to_csv(os.path.join(WORK, "P10_summary.csv"), index=False); PD.to_csv(os.path.join(WORK, "P10_per_distance.csv"), index=False)
pd.DataFrame(ALLP).to_csv(os.path.join(WORK, "P_all_results.csv"), index=False)
