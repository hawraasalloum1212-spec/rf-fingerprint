"""P3. PAIR-AWARE WEIGHTING / REGULARIZED METRIC LEARNING (Methodology 2)

Stage P3 of the ORACLE authentication pipeline (stage 22 of 82 in run order).
Source: notebook cell(s) 32. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== P3. PAIR-AWARE WEIGHTING / REGULARIZED METRIC LEARNING (Methodology 2) =====================
# NOTE: LDA already learns the best linear weighting of the traits. Re-weighting each trait by a constant w_k and then running
# LDA gives the SAME decisions (up to the shrinkage term), so per-trait weights only matter if the scorer uses a fixed metric.
# Therefore three versions, all learned on the gallery recordings only, one global model (no per-pair models):
#   P3a aPAC pair-weighted LDA (Loog, Duin & Haeb-Umbach 2001): the between-radio scatter is re-weighted so that CLOSE
#       (confusable) radio pairs dominate; the data are projected on the top-m directions, then the same LDA.
#       m is chosen on 38 ft validation (as in P2).
#   P3b NCA (Goldberger et al. 2004): learns a full linear metric that maximizes nearest-neighbour correctness, so it focuses
#       on the samples that are closest to another radio; scored with radio prototypes (class means) in the learned space.
#   P3c pair-aware DIAGONAL weights w_k (the reviewer's weighted distance), scored with prototypes:
#       w = (1 - lam) * 1 + lam * w_pair, w_pair_k = mean over the 10 closest radio pairs (gallery) of (mean gap_k / spread_k)^2,
#       normalized to mean 1; lam (regularization toward equal weights) chosen on 38 ft validation from {0, .25, .5, .75, 1}.
from scipy.special import erf
from sklearn.neighbors import NeighborhoodComponentsAnalysis
def apac_dirs(X, y):
    sc_ = StandardScaler().fit(X); Z = sc_.transform(X); cls = np.unique(y); mu = np.stack([Z[y == c].mean(0) for c in cls])
    Sw = LedoitWolf().fit(Z - mu[np.searchsorted(cls, y)]).covariance_; W = _msqrt(Sw, inv=True); m_w = mu @ W
    p = np.array([(y == c).mean() for c in cls]); Sb = np.zeros((Z.shape[1],) * 2)
    for i in range(len(cls)):
        for j in range(i + 1, len(cls)):
            dv = m_w[i] - m_w[j]; D = np.linalg.norm(dv) + 1e-12; w = erf(D / (2 * np.sqrt(2))) / (2 * D ** 2); Sb += p[i] * p[j] * w * np.outer(dv, dv)
    ev_, V = np.linalg.eigh(Sb); V = V[:, np.argsort(-ev_)]; return sc_, W @ V
def fit_apac(gal, rep, n, scen=None):
    X, y, _, _ = train_set(gal, rep, n); sc_, P = apac_dirs(X, y); vscen = scen or ("S3b" if gal == GAL62 else "S3"); best = None
    for m in range(1, P.shape[1] + 1):
        Mm = dict(name=f"_apac_{m}_{tuple(gal)}_{n}", fit_transform=lambda g_, r_, n_, sc0=None, m=m: (lambda Q, m=m: sc_.transform(Q) @ P[:, :m]))
        yv, Sv, _ = scores_m(Mm, vscen, D_VAL, rep, n); gv, iv = gen_imp(yv, Sv); t = thr_for_far(iv, 0.01)
        key = ((gv >= t).mean(), roc_auc_score(np.r_[np.ones(len(gv)), np.zeros(len(iv))], np.r_[gv, iv]), m)
        if best is None or key > best[0]: best = (key, m)
    print(f"  aPAC ({vscen}, n={n}): {best[1]} of {P.shape[1]} directions kept (validation GAR {best[0][0]*100:.1f} %)")
    return lambda Q, m=best[1]: sc_.transform(Q) @ P[:, :m]
def cap_idx(y, cap=3000, seed=0):
    """stratified subsample for NCA (its cost grows with the square of the sample count)"""
    if len(y) <= cap: return np.arange(len(y))
    rng = np.random.default_rng(seed); per = cap // len(np.unique(y))
    return np.concatenate([rng.choice(np.where(y == c)[0], min(per, (y == c).sum()), replace=False) for c in np.unique(y)])
def fit_nca(gal, rep, n, scen=None):
    X, y, _, _ = train_set(gal, rep, n); sc_ = StandardScaler().fit(X); ii = cap_idx(y)
    nca = NeighborhoodComponentsAnalysis(n_components=X.shape[1], init="identity", max_iter=200, random_state=0).fit(sc_.transform(X)[ii], y[ii])
    return lambda Q: nca.transform(sc_.transform(Q))
def fit_diag(gal, rep, n, scen=None):
    X, y, _, _ = train_set(gal, rep, n); sc_ = StandardScaler().fit(X); Z = sc_.transform(X); cls = np.unique(y)
    mu = np.stack([Z[y == c].mean(0) for c in cls]); sd = np.sqrt(np.mean([Z[y == c].var(0) for c in cls], 0)) + 1e-12
    prs = sorted([(np.linalg.norm((mu[i] - mu[j]) / sd), i, j) for i in range(len(cls)) for j in range(i + 1, len(cls))])[:10]
    wp = np.mean([((mu[i] - mu[j]) / sd) ** 2 for _, i, j in prs], 0); wp /= wp.mean(); vscen = scen or ("S3b" if gal == GAL62 else "S3"); best = None
    for lam in [0, 0.25, 0.5, 0.75, 1.0]:
        w = np.sqrt((1 - lam) + lam * wp)
        Ml = dict(name=f"_diag_{lam}_{tuple(gal)}_{n}", scorer="proto", fit_transform=lambda g_, r_, n_, sc0=None, w=w: (lambda Q, w=w: sc_.transform(Q) * w))
        yv, Sv, _ = scores_m(Ml, vscen, D_VAL, rep, n); gv, iv = gen_imp(yv, Sv); t = thr_for_far(iv, 0.01)
        key = ((gv >= t).mean(), roc_auc_score(np.r_[np.ones(len(gv)), np.zeros(len(iv))], np.r_[gv, iv]), -lam)
        if best is None or key > best[0]: best = (key, lam, w)
    nm_ = names_of(rep); print(f"  diagonal weights ({vscen}, n={n}): lam = {best[1]} | weights: " + ", ".join(f"{nm_[i]} {best[2][i]**2:.2f}" for i in range(len(nm_))))
    return lambda Q, w=best[2]: sc_.transform(Q) * w
run_method(dict(name="P3a aPAC pair-weighted LDA", fit_transform=fit_apac))
run_method(dict(name="P3b NCA metric + prototypes", fit_transform=fit_nca, scorer="proto"))
run_method(dict(name="P3c pair-aware diagonal weights + prototypes", fit_transform=fit_diag, scorer="proto"))
def fit_std(gal, rep, n, scen=None):
    X, _, _, _ = train_set(gal, rep, n); sc_ = StandardScaler().fit(X); return lambda Q: sc_.transform(Q)
run_method(dict(name="P3d prototypes on the original traits (control for P3b/P3c)", fit_transform=fit_std, scorer="proto"))
print("\n=== P3 vs BASELINE at the SAME validation GAR ===")
print(compare([BASE["name"], "P3a aPAC pair-weighted LDA", "P3b NCA metric + prototypes", "P3c pair-aware diagonal weights + prototypes",
               "P3d prototypes on the original traits (control for P3b/P3c)"]).to_string())
