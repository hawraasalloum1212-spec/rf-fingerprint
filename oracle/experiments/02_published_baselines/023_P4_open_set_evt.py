"""P4. PAPER 3 (open-set prototypes + extreme value theory) — known-device check

Stage P4 of the ORACLE authentication pipeline (stage 23 of 82 in run order).
Source: notebook cell(s) 33. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== P4. PAPER 3 (open-set prototypes + extreme value theory) — known-device check =====================
# Same folds as A3/A3c: 12 registered radios, 2 development strangers (set the threshold: <= 5 % of them may look registered,
# 38 ft), 2 test strangers (never used for anything but testing). Same gallery recordings, same packet groups.
# Unknown-device scores compared (all from models fitted on the 12 registered radios only):
#   U1 min Mahalanobis distance from the fitted LDA (= A3c's check)
#   U2 EVT on U1: per registered radio, a Weibull is fitted to the largest 20 % of its OWN training distances; the device is
#      "unknown" when it is an outlier for every radio: score = min_c WeibullCDF_c(distance to c)
#   U3 NCA prototypes (P3b metric learned on the 12 registered radios) + the same EVT
from scipy.stats import weibull_min
def evt_fit(dist_own):
    t = np.sort(dist_own)[-max(5, int(0.2 * len(dist_own))):]
    try: c, loc, sc_ = weibull_min.fit(t, floc=0)
    except Exception: c, loc, sc_ = 1.0, 0.0, np.median(t)
    return c, loc, sc_
def openset_fold(gal, tds, reg, dev, tst, rep, n):
    ks = [k for k in keys(gal) if k[0] in reg]; G = [feats(k, rep, n, max(1, n // 8)) for k in ks]
    X = np.concatenate(G); y = np.concatenate([np.full(len(g), S2I[k[0]]) for g, k in zip(G, ks)]); sc_ = StandardScaler().fit(X); Z = sc_.transform(X)
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Z, y); Pi = np.linalg.inv(lda.covariance_); cls = lda.classes_
    md = lambda Zq: np.stack([np.einsum("ij,jk,ik->i", Zq - m, Pi, Zq - m) for m in lda.means_], 1)
    Dtr = md(Z); W1 = [evt_fit(Dtr[y == c, i]) for i, c in enumerate(cls)]
    ii = cap_idx(y); nca = NeighborhoodComponentsAnalysis(n_components=Z.shape[1], init="identity", max_iter=200, random_state=0).fit(Z[ii], y[ii]); E = nca.transform(Z)
    mu = np.stack([E[y == c].mean(0) for c in cls]); ed = lambda Eq: ((Eq[:, None, :] - mu[None]) ** 2).sum(2)
    Etr = ed(E); W3 = [evt_fit(Etr[y == c, i]) for i, c in enumerate(cls)]
    def scores(Q):
        Zq = sc_.transform(Q); D1 = md(Zq); D3 = ed(nca.transform(Zq))
        u2 = np.min(np.stack([weibull_min.cdf(D1[:, i], *W1[i]) for i in range(len(cls))], 1), 1)
        u3 = np.min(np.stack([weibull_min.cdf(D3[:, i], *W3[i]) for i in range(len(cls))], 1), 1)
        return dict(U1=D1.min(1), U2=u2, U3=u3)
    def collect(ds, who):
        out = {u: [] for u in ["U1", "U2", "U3"]}; lab = []
        for k in keys(ds):
            if k[0] not in who: continue
            Q = feats(k, rep, n)
            if not len(Q): continue
            s_ = scores(Q); [out[u].append(s_[u]) for u in out]; lab.append(np.full(len(Q), k[0] in reg))
        return {u: np.concatenate(v) for u, v in out.items()}, np.concatenate(lab)
    v, vl = collect(D_VAL, set(reg) | set(dev)); t, tl = collect(tds, set(reg) | set(tst)); res = {}
    for u in ["U1", "U2", "U3"]:
        thr = np.quantile(v[u][~vl], 0.05)                                  # <= 5 % of development strangers look registered
        res[u] = dict(AUROC=roc_auc_score(tl, -t[u]) * 100, registered_known=(t[u][tl] <= thr).mean() * 100,
                      stranger_guest=(t[u][~tl] > thr).mean() * 100, n_reg=int(tl.sum()), n_str=int((~tl).sum()))
    return res
PERM4 = np.random.default_rng(1).permutation(len(SER)); OS = []
for sc_, tds, gal in [("S3 8-56 ft", D_TEST, D_GAL), ("S3b 62 ft", [62], GAL62)]:
    rep, _, n = cfg("S3")
    for f in tqdm(range(8), desc=f"open-set folds {sc_}"):
        roll = np.roll(PERM4, -2 * f); tst = [SER[i] for i in roll[:2]]; dev = [SER[i] for i in roll[2:4]]; reg = [SER[i] for i in roll[4:]]
        assert not set(tst) & set(dev) and not (set(tst) | set(dev)) & set(reg)
        for u, r in openset_fold(gal, tds, reg, dev, tst, rep, n).items(): OS.append(dict(test=sc_, fold=f, score=u, **r))
OS = pd.DataFrame(OS); NM = {"U1": "U1 LDA Mahalanobis (A3c)", "U2": "U2 LDA Mahalanobis + EVT", "U3": "U3 NCA prototypes + EVT"}
OS["score"] = OS.score.map(NM)
P4T = OS.groupby(["test", "score"]).agg(AUROC=("AUROC", "mean"), AUROC_std=("AUROC", "std"), registered_known=("registered_known", "mean"),
                                        stranger_guest=("stranger_guest", "mean"), registered_decisions=("n_reg", "sum"), stranger_decisions=("n_str", "sum"))
print("=== P4. UNKNOWN-DEVICE DETECTION — mean over 8 folds (%); threshold: <= 5 % of development strangers look registered (38 ft) ===")
print(P4T.round(2).to_string()); P4T.to_csv(os.path.join(WORK, "P4_openset.csv"))
