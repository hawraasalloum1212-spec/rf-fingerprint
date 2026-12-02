"""P2. DISTANCE-ROBUST FEATURE SELECTION (Methodology 1)

Stage P2 of the ORACLE authentication pipeline (stage 20 of 82 in run order).
Source: notebook cell(s) 30. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== P2. DISTANCE-ROBUST FEATURE SELECTION (Methodology 1) =====================
# Rank traits by J_robust (or Fisher J for comparison) computed on the GALLERY recordings (2-62 ft; 2-50 ft for S3b), keep the
# top k, same LDA. k is chosen separately for each scenario on ITS 38 ft validation only: highest validation GAR at 1 % validation FAR,
# ties -> highest validation AUC, then more traits. Nothing is chosen on test.
def ranking(gal, rep, n, crit):
    RM_ = {k: arr(k, rep).mean(0) for k in keys(gal)}; mu_ = np.mean(list(RM_.values()), 0); sd_ = np.std(list(RM_.values()), 0) + 1e-12
    Z_ = {k: (v - mu_) / sd_ for k, v in RM_.items()}; rmean = np.stack([np.mean([Z_[k] for k in Z_ if k[0] == s], 0) for s in SER])
    b = rmean.var(0); wd = np.mean([np.var([Z_[k] for k in Z_ if k[0] == s], 0) for s in SER], 0)
    wp = np.mean([grp_arr((arr(k, rep) - mu_) / sd_, n).var(0) for k in keys(gal) if len(grp_arr(arr(k, rep), n)) > 1], 0)
    score = b / (wd + wp + 1e-12) if crit == "J_robust" else b / (wp + 1e-12)
    return list(np.argsort(-score))
SEL_LOG = []
def make_selector(crit):
    def fit_transform(gal, rep, n, scen=None):
        order = ranking(gal, rep, n, crit); best = None
        vscen = scen or ("S3b" if gal == GAL62 else "S3")
        for k in range(1, len(order) + 1):
            cols = sorted(order[:k]); Mk = dict(name=f"_sel_{crit}_{k}_{tuple(gal)}", fit_transform=lambda g_, r_, n_, sc_=None, c=cols: (lambda Q, c=c: Q[:, c]))
            yv, Sv, _ = scores_m(Mk, vscen, D_VAL, rep, n); gv, iv = gen_imp(yv, Sv); t = thr_for_far(iv, 0.01)
            key = ((gv >= t).mean(), roc_auc_score(np.r_[np.ones(len(gv)), np.zeros(len(iv))], np.r_[gv, iv]), k)
            if best is None or key > best[0]: best = (key, cols)
        nm_ = names_of(rep)
        SEL_LOG.append(dict(criterion=crit, scenario=vscen, features=rep, n=n, k=len(best[1]), val_GAR=best[0][0] * 100, val_AUC=best[0][1] * 100,
                            kept=", ".join(nm_[c] for c in best[1]), dropped=", ".join(nm_[c] for c in range(len(nm_)) if c not in best[1])))
        return lambda Q, c=best[1]: Q[:, c]
    return fit_transform
run_method(dict(name="P2a feature selection, J_robust", fit_transform=make_selector("J_robust")))
run_method(dict(name="P2b feature selection, Fisher J", fit_transform=make_selector("Fisher_J")))
print("\n=== P2 SELECTED TRAITS (chosen on 38 ft validation) ===")
print(pd.DataFrame(SEL_LOG).drop_duplicates(["criterion", "scenario", "features", "n"]).to_string(index=False))
print("\n=== P2 vs BASELINE at the SAME validation GAR (fair comparison) ===")
print(compare([BASE["name"], "P2a feature selection, J_robust", "P2b feature selection, Fisher J"]).to_string())
