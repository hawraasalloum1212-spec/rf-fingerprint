"""Evaluation harness: representations, classifiers, the three scenarios (S1-S3)

Stage eval of the ORACLE authentication pipeline (stage 5 of 82 in run order).
Source: notebook cell(s) 9. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
REPS = {"channel-free (filter + all traits)": ("cf2", None), "channel-free without CFO": ("cf2", slice(2, None)),
        "CFO only": ("cf2", slice(0, 1)), "before filter (frame-aligned raw)": ("raw", None), "channel shape |H| (control)": ("hshape", None)}
CANDIDATES = [r for r in REPS if not r.startswith("channel shape")]
KINDS = ["LDA", "LR", "gallery (your idea)"]
def feats(k, rep, n, stride=None, part="all"):
    fs, sl = REPS[rep]; A = FF[k][fs].astype(np.float64); A = A if sl is None else A[:, sl]; L = len(A)
    A = A[{"all": slice(None), "first": slice(0, int(0.4 * L)), "last": slice(L // 2, None)}[part]]
    stride = stride or n; st = np.arange(0, len(A) - n + 1, stride); c = np.r_[np.zeros((1, A.shape[1])), np.cumsum(A, 0)]
    return (c[st + n] - c[st]) / n
keys = lambda ds, runs=(1, 2): [k for k in KEYS if k[1] in ds and k[2] in runs]

class Gallery:
    def fit(self, X, y, rec):
        self.classes_ = np.unique(y); self.mu = X.mean(0); R, lab = [], []
        for r in np.unique(rec):
            v = X[rec == r].mean(0) - self.mu; R.append(v / (np.linalg.norm(v) + 1e-12)); lab.append(y[rec == r][0])
        self.R, self.lab = np.stack(R), np.array(lab); return self
    def scores(self, X):
        Z = X - self.mu; Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12; C = Z @ self.R.T
        return np.stack([C[:, self.lab == c].max(1) for c in self.classes_], 1)

_MODELS = {}
def fit_model(kind, enr, rep, n, part="all"):
    key = (kind, tuple(enr), rep, n, part)
    if key in _MODELS: return _MODELS[key]
    G = [feats(k, rep, n, max(1, n // 8), part) for k in enr]
    X = np.concatenate(G); y = np.concatenate([np.full(len(g), S2I[k[0]]) for g, k in zip(G, enr)])
    rec = np.concatenate([np.full(len(g), i) for i, g in enumerate(G)])
    sc = StandardScaler().fit(X); Xs = sc.transform(X)
    if kind == "gallery (your idea)": m = Gallery().fit(Xs, y, rec); raw, fill = (lambda Q: m.scores(sc.transform(Q))), -2.0
    else:
        m = (LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto") if kind == "LDA" else LogisticRegression(C=1.0, max_iter=1000)).fit(Xs, y)
        raw, fill = (lambda Q: m.predict_proba(sc.transform(Q))), 0.0
    cls = m.classes_
    def full(Q): out = np.full((len(Q), len(SER)), fill); out[:, cls] = raw(Q); return out
    _MODELS[key] = full; return full

def scores_for(scen, ds, rep, kind, n, gal=None):
    """returns true radio, 16 claim scores per decision, and the recording of each decision"""
    Y, S, R = [], [], []
    def add(f, k, part):
        Q = feats(k, rep, n, None, part)
        if len(Q): S.append(f(Q)); Y.append(np.full(len(Q), S2I[k[0]])); R.extend([f"{k[0]}|{k[1]}|{k[2]}"] * len(Q))
    if scen == "S3":
        f = fit_model(kind, keys(gal), rep, n)
        for k in keys(ds): add(f, k, "all")
    else:
        for d in ds:
            for re_ in (1, 2):
                enr = keys([d], (re_,))
                if len({k[0] for k in enr}) < len(SER): continue
                if scen == "S1":
                    f = fit_model(kind, enr, rep, n, "first")
                    for k in enr: add(f, k, "last")
                else:
                    f = fit_model(kind, enr, rep, n)
                    for k in keys([d], (3 - re_,)): add(f, k, "all")
    return np.concatenate(Y), np.concatenate(S), np.array(R)

cfo_gal = np.array([np.mean([np.median(FF[k]["cf2"][:, 0]) for k in keys(D_GAL) if k[0] == s]) for s in SER])
TWIN = np.array([np.argsort(np.abs(cfo_gal - cfo_gal[c]))[1] for c in range(len(SER))])
print("closest-CFO twin of each radio:", {SER[c]: SER[TWIN[c]] for c in range(len(SER))})
def split(y, S):
    g = S[np.arange(len(y)), y]; mk = np.ones_like(S, bool); mk[np.arange(len(y)), y] = False
    return g, S[mk], S[np.arange(len(y)), TWIN[y]]
def eer_tau(y, S):
    g, i, _ = split(y, S); fpr, tpr, th = roc_curve(np.r_[np.ones(len(g)), np.zeros(len(i))], np.r_[g, i])
    j = np.nanargmin(np.abs(fpr - (1 - tpr))); return th[j]
def boot_ci(correct, R, B=2000, seed=0):
    codes, uniq = pd.factorize(R); hit = np.bincount(codes, correct.astype(float)); tot = np.bincount(codes)
    i = np.random.default_rng(seed).integers(0, len(uniq), (B, len(uniq))); v = hit[i].sum(1) / tot[i].sum(1)
    return np.percentile(v, 2.5), np.percentile(v, 97.5)
def metrics(yt, St, Rt, tau):
    p = St.argmax(1); pr, rc, f1, _ = precision_recall_fscore_support(yt, p, average="macro", zero_division=0)
    g, i, tw = split(yt, St); t = np.r_[np.ones(len(g)), np.zeros(len(i))]; s = np.r_[g, i]
    fpr, tpr, _ = roc_curve(t, s); j = np.nanargmin(np.abs(fpr - (1 - tpr))); lo, hi = boot_ci(p == yt, Rt)
    return dict(acc=(p == yt).mean(), acc_lo=lo, acc_hi=hi, prec=pr, rec=rc, f1=f1, auc=roc_auc_score(t, s),
                eer=(fpr[j] + 1 - tpr[j]) / 2, GAR=(g >= tau).mean(), FAR=(i >= tau).mean(), FAR_twin=(tw >= tau).mean(), decisions=len(yt))

SCEN = {"S1": "same recording (paper's setting)", "S2": "new recording, enrolled place", "S3": "never-enrolled distance"}
RES = []; t0 = time.time()
for sc_ in SCEN:
    for rep in REPS:
        for kind in KINDS:
            for n in NS:
                if sc_ == "S1" and n > 64: continue                      # S1 test part has ~half a recording
                yv, Sv, _ = scores_for(sc_, D_VAL, rep, kind, n, gal=D_GAL)
                yt, St, Rt = scores_for(sc_, D_TEST, rep, kind, n, gal=D_GAL)
                RES.append(dict(scenario=sc_, representation=rep, classifier=kind, frames=n, val_acc=(Sv.argmax(1) == yv).mean(),
                                **metrics(yt, St, Rt, eer_tau(yv, Sv))))
        print(f"{sc_} done ({time.time()-t0:.0f}s)")
    _MODELS.clear()
RES = pd.DataFrame(RES); RES.to_csv(os.path.join(WORK, "results_all.csv"), index=False)
pc = ["val_acc", "acc", "prec", "rec", "f1", "auc", "eer", "GAR", "FAR", "FAR_twin"]
for sc_, name in SCEN.items():
    T = RES[RES.scenario == sc_].set_index(["representation", "classifier", "frames"])
    T = T.assign(**{c: (T[c] * 100).round(2) for c in pc})[pc + ["decisions"]]
    print(f"\n=== {sc_}: {name.upper()} — TEST (%), thresholds from 38 ft ===\n" + T.to_string())
