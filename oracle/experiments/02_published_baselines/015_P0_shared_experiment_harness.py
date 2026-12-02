"""P0. SHARED HARNESS FOR THE PAPER EXPERIMENTS (run once, right after section 5)

Stage P0 of the ORACLE authentication pipeline (stage 15 of 82 in run order).
Source: notebook cell(s) 25. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== P0. SHARED HARNESS FOR THE PAPER EXPERIMENTS (run once, right after section 5) =====================
# Every method below is evaluated with EXACTLY the A1/A2 protocol: same recordings, same packet groups (feats), same
# enrollment per scenario (S1 first 40 % -> last 50 %, S2 run -> other run, S3 2-62 ft, S3b 2-50 ft), same claimed-identity
# rule (accept claim j if score_j >= global threshold) with thresholds from 38 ft only. A method may change
#   (a) a feature transform, LEARNED ONLY on the enrollment recordings of the scenario's gallery (2-62 ft, or 2-50 ft for S3b),
#   (b) the scorer (LDA by default), (c) a transductive alignment of unlabeled probe sessions (reported separately).
# Operating points: 1 % and 0.1 % validation FAR, and "same validation GAR as the baseline at 1 %" (the fairness check:
# a method must beat the baseline at the SAME genuine acceptance, not just by being stricter).
import warnings; warnings.filterwarnings("ignore", message="All-NaN slice"); warnings.filterwarnings("ignore", category=RuntimeWarning)
from scipy.stats import beta as _beta
from sklearn.covariance import LedoitWolf
GAL62 = [d for d in D_GAL if d != 62]
REP0 = CHOSEN["S3"][0]; _fs, _sl = REPS[REP0]
def names_of(rep):
    fs, sl = REPS[rep]; nm = list(CF2_NAMES) if fs == "cf2" else (list(CF_NAMES) if fs == "cf" and len(CF_NAMES) == FF[KEYS[0]]["cf"].shape[1] else [f"{fs}{i}" for i in range(FF[KEYS[0]][fs].shape[1])])
    return nm if sl is None else list(np.array(nm)[sl])
NAMES = names_of(REP0)
def thr_for_far(imp, far):
    s = np.sort(imp)[::-1]; k = int(np.floor(far * len(s))); return np.nextafter(s[k], np.inf) if k < len(s) else -np.inf
def cfg(scen): return CHOSEN["S3" if scen == "S3b" else scen]
def gal_of(scen): return GAL62 if scen == "S3b" else D_GAL
def arr(k, rep):
    fs, sl = REPS[rep]; A = FF[k][fs].astype(np.float64); return A if sl is None else A[:, sl]
def grp_arr(A, n, stride=None):
    stride = stride or n; st = np.arange(0, len(A) - n + 1, stride)
    if not len(st): return np.zeros((0, A.shape[1]))
    c = np.r_[np.zeros((1, A.shape[1])), np.cumsum(A, 0)]; return (c[st + n] - c[st]) / n
def train_set(gal, rep, n):
    """training groups of the transform: gallery recordings, overlapping groups exactly as fit_model builds them"""
    ks = keys(gal); G = [feats(k, rep, n, max(1, n // 8)) for k in ks]
    return (np.concatenate(G), np.concatenate([np.full(len(g), S2I[k[0]]) for g, k in zip(G, ks)]),
            np.concatenate([np.full(len(g), k[1]) for g, k in zip(G, ks)]), np.concatenate([np.full(len(g), i) for i, g in enumerate(G)]))
IDENT = lambda Q: Q
_TF = {}
def transform_for(M, scen, rep, n):
    if "fit_transform" not in M: return IDENT
    key = (M["name"], scen, rep, n)                                    # learned per scenario: its gallery, packet count and validation
    if key not in _TF: _TF[key] = M["fit_transform"](gal_of(scen), rep, n, scen)
    return _TF[key]
def fit_scorer(M, T, enr, rep, n, part):
    G = [feats(k, rep, n, max(1, n // 8), part) for k in enr]
    X = T(np.concatenate(G)); y = np.concatenate([np.full(len(g), S2I[k[0]]) for g, k in zip(G, enr)])
    sc = StandardScaler(with_std=(M.get("scorer", "lda") == "lda")).fit(X); Z = sc.transform(X); cls = np.unique(y)   # prototypes: keep the learned metric
    if M.get("scorer", "lda") == "lda":
        m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Z, y); raw = m.predict_proba
    else:                                                                  # prototype scorer: softmax(-d^2 / 2) to class means
        mu = np.stack([Z[y == c].mean(0) for c in cls])
        def raw(Zq):
            d2 = ((Zq[:, None, :] - mu[None]) ** 2).sum(2); l = -0.5 * d2; l -= l.max(1, keepdims=True); p = np.exp(l); return p / p.sum(1, keepdims=True)
    st = dict(mu=Z.mean(0), C=LedoitWolf().fit(Z).covariance_)
    def f(Q, prestd=False):
        out = np.zeros((len(Q), len(SER))); out[:, cls] = raw(Q if prestd else sc.transform(T(Q))); return out
    return f, sc, st
def _msqrt(C, inv=False):
    w, V = np.linalg.eigh(C); w = np.clip(w, 1e-9, None); return (V * (w ** (-0.5 if inv else 0.5))) @ V.T
_SM = {}
def scores_m(M, scen, ds, rep=None, n=None):
    """same decisions as scores_for; returns y, scores, recording ids"""
    rep = rep or cfg(scen)[0]; n = n or cfg(scen)[2]; key = (M["name"], scen, tuple(ds), rep, n)
    if key in _SM: return _SM[key]
    T = transform_for(M, scen, rep, n); Y, S, R = [], [], []
    def add(f, k, part, P=None):
        Q = feats(k, rep, n, None, part)
        if len(Q): S.append(f(Q) if P is None else P); Y.append(np.full(len(Q), S2I[k[0]])); R.extend([f"{k[0]}|{k[1]}|{k[2]}"] * len(Q))
    if scen in ("S3", "S3b"):
        f, sc, st = fit_scorer(M, T, keys(gal_of(scen)), rep, n, "all")
        for d in ds:
            ks = [k for k in keys([d]) if len(feats(k, rep, n))]
            if M.get("adapt") == "coral" and ks:                           # transductive: align this unlabeled session to enrollment
                Zs = [sc.transform(T(feats(k, rep, n))) for k in ks]; Za = np.concatenate(Zs)
                A_ = _msqrt(LedoitWolf().fit(Za).covariance_, inv=True) @ _msqrt(st["C"]); mu_t = Za.mean(0)
                for k, Z in zip(ks, Zs): add(None, k, "all", f((Z - mu_t) @ A_ + st["mu"], prestd=True))
            else:
                for k in ks: add(f, k, "all")
    else:
        for d in ds:
            for re_ in (1, 2):
                enr = keys([d], (re_,))
                if len({k[0] for k in enr}) < len(SER): continue
                if scen == "S1":
                    f, _, _ = fit_scorer(M, T, enr, rep, n, "first")
                    for k in enr: add(f, k, "last")
                else:
                    f, _, _ = fit_scorer(M, T, enr, rep, n, "all")
                    for k in keys([d], (3 - re_,)): add(f, k, "all")
    _SM[key] = (np.concatenate(Y), np.concatenate(S), np.array(R)); return _SM[key]
def gen_imp(y, S):
    i = np.arange(len(y)); mk = np.ones_like(S, bool); mk[i, y] = False; return S[i, y], S[mk]
def global_at_gar(y, S, gar):
    g = np.sort(gen_imp(y, S)[0])[::-1]; k = int(np.clip(np.ceil(gar / 100 * len(g) - 1e-9), 1, len(g))); return g[k - 1]
def pair_counts(y, A):
    acc = np.zeros((len(SER), len(SER)), int); att = np.zeros(len(SER), int)
    for t in np.unique(y): acc[t] = A[y == t].sum(0); att[t] = (y == t).sum()
    np.fill_diagonal(acc, 0); return acc, att
def ev(y, S, R, tau, seed=0):
    A = S >= tau; i = np.arange(len(y)); g = A[i, y]; mk = np.ones_like(A, bool); mk[i, y] = False
    acc, att = pair_counts(y, A); rate = np.where(att[:, None] > 0, acc / np.maximum(att[:, None], 1), np.nan); np.fill_diagonal(rate, np.nan)
    w = np.unravel_index(np.nanargmax(rate), rate.shape); codes, uniq = pd.factorize(R)
    B = np.random.default_rng(seed).integers(0, len(uniq), (2000, len(uniq)))
    gh, gn = np.bincount(codes, g.astype(float)), np.bincount(codes); ih, inn = np.bincount(codes, (A & mk).sum(1)), np.bincount(codes, mk.sum(1))
    GB, FB = gh[B].sum(1) / gn[B].sum(1) * 100, ih[B].sum(1) / inn[B].sum(1) * 100
    gs, im = gen_imp(y, S)
    return dict(acc=(S.argmax(1) == y).mean() * 100, AUC=roc_auc_score(np.r_[np.ones(len(gs)), np.zeros(len(im))], np.r_[gs, im]) * 100,
                GAR=g.mean() * 100, GAR_CI=f"{np.percentile(GB, 2.5):.1f}-{np.percentile(GB, 97.5):.1f}", FAR=A[mk].mean() * 100,
                FAR_CI=f"{np.percentile(FB, 2.5):.2f}-{np.percentile(FB, 97.5):.2f}", worst_pair_FAR=np.nanmax(rate) * 100,
                worst_pair=(f"{SER[w[0]]} as {SER[w[1]]}" if np.nanmax(rate) > 0 else "none"), worst_acc_att=f"{acc[w]}/{att[w[0]]}",
                pairs_accepted=int((acc > 0).sum()), decisions=len(y))
SCEN_P = {"S1": "S1 same recording", "S2": "S2 new recording", "S3": "S3 never-enrolled 8-56 ft", "S3b": "S3b 62 ft (exploratory)"}
METHODS, ALLP, PERD, BASE_VGAR, TAUS = {}, [], [], {}, {}
def run_method(M, scens=("S1", "S2", "S3", "S3b"), quiet=False):
    """evaluates one method on every scenario; the baseline must run first (it fixes the matched-GAR operating point)"""
    METHODS[M["name"]] = M; rows = []
    for sc_ in scens:
        tds = [62] if sc_ == "S3b" else D_TEST
        yv, Sv, Rv = scores_m(M, sc_, D_VAL); yt, St, Rt = scores_m(M, sc_, tds)
        _, iv = gen_imp(yv, Sv); ops = {"1 % val FAR": thr_for_far(iv, 0.01), "0.1 % val FAR": thr_for_far(iv, 0.001)}
        if sc_ in BASE_VGAR: ops["baseline's val GAR"] = global_at_gar(yv, Sv, BASE_VGAR[sc_])
        for op, tau in ops.items():
            gv, iv_ = gen_imp(yv, Sv); r = dict(method=M["name"], scenario=SCEN_P[sc_], operating_point=op, val_GAR=(gv >= tau).mean() * 100,
                                                val_FAR=(iv_ >= tau).mean() * 100, **ev(yt, St, Rt, tau)); rows.append(r); TAUS[(M["name"], sc_, op)] = tau
        if sc_ == "S3":
            for d in D_TEST:
                y_, S_, R_ = scores_m(M, "S3", [d]); PERD.append(dict(method=M["name"], distance=f"{d} ft", **{k: ev(y_, S_, R_, ops["1 % val FAR"])[k] for k in ["GAR", "FAR", "worst_pair_FAR", "worst_pair", "pairs_accepted"]}))
        if sc_ == "S3b":
            PERD.append(dict(method=M["name"], distance="62 ft", **{k: rows[-3 if sc_ in BASE_VGAR else -2][k] for k in ["GAR", "FAR", "worst_pair_FAR", "worst_pair", "pairs_accepted"]}))
    ALLP.extend(rows)
    if not quiet:
        T_ = pd.DataFrame(rows).set_index(["scenario", "operating_point"]).drop(columns="method")
        print(f"\n=== {M['name']} — TEST (%), thresholds from 38 ft ===\n" + T_.round(3).to_string())
    return rows
def compare(names, op="baseline's val GAR", cols=("GAR", "FAR", "worst_pair_FAR", "pairs_accepted", "acc", "AUC")):
    D = pd.DataFrame(ALLP); D = D[D.method.isin(names) & (D.operating_point == op)]
    return D.pivot_table(index="scenario", columns="method", values=list(cols), sort=False)[list(cols)].round(3)

# ---- baseline: must reproduce your A1 numbers exactly ----
BASE = dict(name="B0 baseline LDA (A1/A2)")
A1_REF = {("S1", "1 % val FAR"): (99.789, 0.302, 10.526), ("S2", "1 % val FAR"): (99.789, 2.765, 16.667), ("S3", "1 % val FAR"): (98.523, 0.745, 46.667),
          ("S3b", "1 % val FAR"): (58.889, 4.370, 100.0), ("S1", "0.1 % val FAR"): (99.789, 0.028, 3.448), ("S2", "0.1 % val FAR"): (99.474, 0.688, 10.0),
          ("S3", "0.1 % val FAR"): (95.570, 0.113, 10.0), ("S3b", "0.1 % val FAR"): (48.889, 1.852, 100.0)}
rows0 = run_method(BASE, quiet=True)
for r in rows0:
    sc_ = [k for k, v in SCEN_P.items() if v == r["scenario"]][0]; ref = A1_REF.get((sc_, r["operating_point"]))
    if ref: print(f"baseline check {r['scenario']}, {r['operating_point']}: GAR {r['GAR']:.3f} / FAR {r['FAR']:.3f} / worst {r['worst_pair_FAR']:.3f} vs A1 {ref} -> "
                  f"{'REPRODUCED' if np.allclose([r['GAR'], r['FAR'], r['worst_pair_FAR']], ref, atol=0.01) else 'DIFFERS - stop and check'}")
    if r["operating_point"] == "1 % val FAR": BASE_VGAR[sc_] = r["val_GAR"]
ALLP[:] = [r for r in ALLP if r["method"] != BASE["name"]]; PERD[:] = [p for p in PERD if p["method"] != BASE["name"]]
rows0 = run_method(BASE)                                                    # again, now with the matched-GAR operating point
print("baseline validation GAR at 1 % FAR (the matched-GAR operating point for every method):", {k: round(v, 2) for k, v in BASE_VGAR.items()})
