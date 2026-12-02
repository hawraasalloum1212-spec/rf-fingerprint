"""P9. HOW CERTAIN IS THE WORST-PAIR FAR?

Stage P9 of the ORACLE authentication pipeline (stage 29 of 82 in run order).
Source: notebook cell(s) 40. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== P9. HOW CERTAIN IS THE WORST-PAIR FAR? =====================
# Two different questions (the reviewer's point B):
#  (i)  a PRESELECTED pair: the strongest attacker-target pair on 38 ft validation; its test rate with a Clopper-Pearson 95 % CI
#       and a recording-bootstrap CI. This is an honest estimate of one pair's risk.
#  (ii) the MAXIMUM over all 240 pairs on test: re-selected inside every bootstrap resample of recordings. Taking a maximum of
#       many small noisy rates is biased upward, so this distribution is wider and its centre is optimistic for the attacker.
def cp_ci(k, n, a=0.05):
    lo = 0.0 if k == 0 else _beta.ppf(a / 2, k, n - k + 1); hi = 1.0 if k == n else _beta.ppf(1 - a / 2, k + 1, n - k); return lo * 100, hi * 100
def worst_pair_uncertainty(name, scen="S3", op="1 % val FAR", nb=2000):
    yv, Sv, _ = scores_m(METHODS[name], scen, D_VAL); yt, St, Rt = scores_m(METHODS[name], scen, [62] if scen == "S3b" else D_TEST)
    tau = TAUS[(name, scen, op)]; _, a, c = max((Sv[yv == a, c].max(), a, c) for a in np.unique(yv) for c in range(len(SER)) if a != c)
    A = St >= tau; m = yt == a; k, nn = int(A[m, c].sum()), int(m.sum()); lo, hi = cp_ci(k, nn)
    codes, uniq = pd.factorize(Rt); rng = np.random.default_rng(0); mx, pre = [], []
    rec_of = [np.where(codes == r)[0] for r in range(len(uniq))]
    for _ in range(nb):
        idx = np.concatenate([rec_of[r] for r in rng.integers(0, len(uniq), len(uniq))]); y_, A_ = yt[idx], A[idx]
        acc, att = pair_counts(y_, A_); rate = np.where(att[:, None] > 0, acc / np.maximum(att[:, None], 1), np.nan); np.fill_diagonal(rate, np.nan)
        mx.append(np.nanmax(rate) * 100); pre.append(rate[a, c] * 100 if att[a] > 0 else np.nan)
    acc, att = pair_counts(yt, A); rate = acc / np.maximum(att[:, None], 1); np.fill_diagonal(rate, 0)
    return dict(method=name, scenario=SCEN_P[scen], operating_point=op, preselected_pair=f"{SER[a]} as {SER[c]}", preselected_rate=k / max(nn, 1) * 100,
                preselected_acc_att=f"{k}/{nn}", preselected_CP_CI=f"{lo:.1f}-{hi:.1f}", preselected_boot_CI=f"{np.nanpercentile(pre, 2.5):.1f}-{np.nanpercentile(pre, 97.5):.1f}",
                observed_max=rate.max() * 100, max_boot_median=np.median(mx), max_boot_CI=f"{np.percentile(mx, 2.5):.1f}-{np.percentile(mx, 97.5):.1f}")
U9 = [worst_pair_uncertainty(BASE["name"], sc_, op) for sc_ in ["S3", "S3b"] for op in ["1 % val FAR", "0.1 % val FAR"]]
print("=== P9. WORST-PAIR UNCERTAINTY — baseline (%) ===")
print(pd.DataFrame(U9).set_index(["scenario", "operating_point"]).drop(columns="method").round(2).to_string())
print("-> preselected_* = risk of the pair a designer would flag on validation; max_boot_* = how unstable the 'worst pair' number itself is.")
