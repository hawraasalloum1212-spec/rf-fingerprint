"""E16. NEW VERIFIERS FOR HARDWARE LOOK-ALIKES: (A1) cohort likelihood ratio, (A2) channel-robust LR, (C) worst-pair (CVaR) metric

Stage E16 of the ORACLE authentication pipeline (stage 68 of 82 in run order).
Source: notebook cell(s) 98. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== E16. NEW VERIFIERS FOR HARDWARE LOOK-ALIKES: (A1) cohort likelihood ratio, (A2) channel-robust LR, (C) worst-pair (CVaR) metric =====================
# Same full open set as E12: 10 KNOWN radios train everything; 4 NEW radios registered from ONE recording (26 ft, run 1); 2 STRANGERS
# never trained, never registered (they only attack). Every method uses the same two checks (score threshold + distance gate); only the SCORE changes:
#   M0  current system: LDA posterior  P(c|x) = e^(-d_c^2/2) / sum_j e^(-d_j^2/2)
#   A1  cohort likelihood ratio: S = log p(x|c) - log mean_{j in B_c} p(x|j), B_c = the 3 registered radios most similar to c
#       ("does it look like c MORE than like c's look-alikes?")
#   A2  channel-robust LR: S_robust = min over SNR s' in {s-3, s, s+3 dB} of the A1 score (reference a_c + b*s' moves with s'):
#       accept only if the claim survives every plausible channel condition
#   C   worst-pair metric learning: a linear map L learned on the KNOWN radios with
#       loss = mean(l) + lambda * CVaR_alpha(l) + mu*||L - I||^2,  l_ij = softplus(m + |L e_i,own|^2 - |L e_i,j|^2)
#       (CVaR = average of the worst alpha share of impostor losses -> training focuses on the hardest look-alike pairs)
#       settings fixed BEFORE testing: m = 1, lambda = 1, alpha = 0.05, mu = 0.1, 300 Adam steps
# Every method is run on the same grid of settings, all from VALIDATION data of the KNOWN radios: score threshold (insider FAR
# 0.05 % ... 10 %) x gate radius (99.9 % ... 70 % of genuine windows inside). FAIR COMPARISON (ROC-style): for each GAR level we report
# the LOWEST attack acceptance a method can reach while keeping at least that GAR. Same rule for every method.
# Unknown strangers are never used for anything except testing.
assert "M10" in globals(), "run E10 (v2) first (defines M10)"
import copy, traceback
from collections import defaultdict
from tqdm import tqdm
import matplotlib.pyplot as plt
SNR = lambda k: float(INFO[k]["snr_db"])
HAS_UNTOUCHED = "untouched" in globals() and "FF_B" in globals()
SPLITS16 = {"paper split": ([2, 14, 26, 50, 62], [38], [8, 20, 32, 44, 56]), "confirmation split": ([8, 26, 44, 62], [32], [14, 20, 38, 50, 56])}
PACKETS16, K_COH, DSNR = [256, 512], 3, 3.0
FARS16 = np.array([0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10])     # score thresholds: insider FAR on VALIDATION (0.001 = current system)
GQ16 = np.array([0.999, 0.99, 0.97, 0.95, 0.90, 0.85, 0.80, 0.70])           # gate radii: share of GENUINE validation windows inside
CV = dict(m=1.0, lam=1.0, alpha=0.05, mu=0.1, steps=300, lr=0.01, max_win=3000)
FOLDS16 = []
for sd in range(5):
    perm = list(np.array(SER)[np.random.default_rng(100 + sd).permutation(len(SER))])          # same partitions as E12-E15
    for j in range(0, len(SER), 4):
        FOLDS16.append((perm[j:j + 4], [perm[(j + 4 + t) % len(SER)] for t in range(2)]))

def avg_fp(m, n, ks):
    G = [(feats(k, repS, n, max(1, n // 8)), k) for k in ks]; G = [(g, k) for g, k in G if len(g) and np.isfinite(SNR(k))]
    if not G: return None
    zm = np.stack([(m.sc.transform(g) @ m.Pp).mean(0) for g, _ in G]); s = np.array([SNR(k) for _, k in G])
    return zm.mean(0) - m.b * s.mean()

def lse(X, axis): mx = X.max(axis, keepdims=True); return (mx + np.log(np.exp(X - mx).sum(axis, keepdims=True))).squeeze(axis)

def learn_cvar(m, ks, n, seed=0):
    """worst-pair-aware linear metric on the KNOWN radios' enrollment windows (whitened by the main model's covariance)"""
    W = np.linalg.cholesky(m.P + 1e-9 * np.eye(len(m.P)))                    # z W : Mahalanobis -> Euclidean
    Z, Y, S = [], [], []
    for k in ks:
        g = feats(k, repS, n, max(1, n // 8))
        if len(g) and np.isfinite(SNR(k)): Z.append(m.sc.transform(g) @ m.Pp); Y += [S2I[k[0]]] * len(g); S += [SNR(k)] * len(g)
    Z, Y, S = np.concatenate(Z), np.array(Y), np.array(S); rng = np.random.default_rng(seed)
    if len(Z) > CV["max_win"]: i = rng.choice(len(Z), CV["max_win"], replace=False); Z, Y, S = Z[i], Y[i], S[i]
    cls = m.cls; M = np.stack([m.a[c] for c in cls]); yi = np.array([cls.index(y) for y in Y])
    E = ((Z[:, None] - (M[None] + m.b[None, None] * S[:, None, None])) @ W)                   # n x C x d residuals, whitened
    own = E[np.arange(len(E)), yi]; mask = np.ones(E.shape[:2], bool); mask[np.arange(len(E)), yi] = False
    d = E.shape[2]; L = np.eye(d); mA, vA = np.zeros_like(L), np.zeros_like(L); b1, b2 = 0.9, 0.999
    for t in range(1, CV["steps"] + 1):
        go = ((own @ L.T) ** 2).sum(1); hi = ((E @ L.T) ** 2).sum(2)
        arg = CV["m"] + go[:, None] - hi; l = np.logaddexp(0, arg); sg = 0.5 * (1 + np.tanh(arg / 2))
        lv = l[mask]; N = lv.size; kk = max(1, int(CV["alpha"] * N)); thr = np.partition(lv, N - kk)[N - kk]
        coef = np.where(mask, 1.0 / N + CV["lam"] * (l >= thr) / kk, 0.0) * sg                  # d loss / d arg
        A = np.einsum("n,ni,nj->ij", coef.sum(1), own, own) - np.einsum("nc,nci,ncj->ij", coef, E, E)
        grad = 2 * L @ A + 2 * CV["mu"] * (L - np.eye(d))
        mA = b1 * mA + (1 - b1) * grad; vA = b2 * vA + (1 - b2) * grad ** 2
        L -= CV["lr"] * (mA / (1 - b1 ** t)) / (np.sqrt(vA / (1 - b2 ** t)) + 1e-8)
    return W @ L.T                                                            # z -> learned space: (z - ref) @ T

def scores16(m, T, nb, mu, s):
    """per window, per registered radio: distances and the four scores"""
    cls = m.cls; Z = m.sc.transform(mu) @ m.Pp
    def d2_at(s_):
        df = Z[:, None] - np.stack([m.a[c] + m.b * s_ for c in cls])[None]; return np.einsum("nci,ij,ncj->nc", df, m.P, df), df
    d2, df = d2_at(s); LL = -0.5 * d2
    post = np.exp(LL - lse(LL, 1)[:, None])
    def coh(LLx): return np.stack([LLx[:, j] - (lse(LLx[:, nb[c]], 1) - np.log(len(nb[c]))) for j, c in enumerate(cls)], 1)
    A1 = coh(LL); A2 = np.minimum.reduce([coh(-0.5 * d2_at(s + e)[0]) for e in (-DSNR, 0.0, DSNR)])
    dC = ((df @ T) ** 2).sum(2); LC = -0.5 * dC; postC = np.exp(LC - lse(LC, 1)[:, None])
    return dict(d2=d2, dC=dC, M0=post, A1=A1, A2=A2, C=postC)

METH16 = {"M0 current (LDA posterior)": ("M0", "d2"), "A1 cohort likelihood ratio": ("A1", "d2"),
          "A2 channel-robust LR": ("A2", "d2"), "C worst-pair (CVaR) metric": ("C", "dC")}
ACC16, ERRS16 = defaultdict(list), []
for sname, (gal, val, tst) in SPLITS16.items():
    for n_ in PACKETS16:
        for new, strangers in tqdm(FOLDS16, desc=f"{sname[:5]} | {n_}"):
            try:
                known_keys = [k for k in keys(gal) if k[0] not in set(new) | set(strangers)]
                m = M10(known_keys, n_, True); T = learn_cvar(m, known_keys, n_)
                for h in new:
                    a_ = avg_fp(m, n_, [k for k in keys([26], (1,)) if k[0] == h])
                    if a_ is not None: m.a[S2I[h]] = a_; m.cls = sorted(set(m.cls) | {S2I[h]})
                reg = list(m.cls); dist = lambda u, v: float((m.a[u] - m.a[v]) @ m.P @ (m.a[u] - m.a[v]))
                nb = {c: [reg.index(o) for o in sorted([o for o in reg if o != c], key=lambda o: dist(c, o))[:K_COH]] for c in reg}
                known_i = [c for c in reg if SER[c] not in new]
                # thresholds from validation windows of the KNOWN radios only: score thresholds at insider FAR FARS16, gate radii at GQ16
                G, IMP = defaultdict(list), defaultdict(list); kidx = [reg.index(c) for c in known_i]
                for k in keys(val):
                    c = S2I[k[0]]
                    if c not in known_i or not np.isfinite(SNR(k)): continue
                    mu = feats(k, repS, n_)
                    if not len(mu): continue
                    sc_ = scores16(m, T, nb, mu, SNR(k)); j = reg.index(c)
                    for key in ["d2", "dC"]: G[key].append(sc_[key][:, j])
                    oth = [i for i in kidx if i != j]
                    for key in ["M0", "A1", "A2", "C"]: IMP[key].append(sc_[key][:, oth].ravel())
                RAD = {k_: np.quantile(np.concatenate(v), GQ16) for k_, v in G.items()}
                TH = {meth: np.array([max(thr_for_far(np.concatenate(IMP[key]), f), -np.inf if key in ("A1", "A2") else np.nextafter(0, 1)) for f in FARS16])
                      for meth, (key, dk) in METH16.items()}
                a_str = {h: avg_fp(m, n_, [k for k in keys(gal) if k[0] == h]) for h in strangers}       # labelling only
                closest = {h: min(reg, key=lambda c: float((a_str[h] - m.a[c]) @ m.P @ (a_str[h] - m.a[c]))) for h in strangers if a_str[h] is not None}
                lookalike_new = {SER[c]: reg[nb[c][0]] for c in reg if SER[c] in new}
                datas = [("development", None)] + ([("UNTOUCHED", tst)] if HAS_UNTOUCHED else [])
                for dname, ud in datas:
                    def collect():
                        out = defaultdict(list)
                        for k in keys(tst):
                            if not np.isfinite(SNR(k)) or (S2I[k[0]] not in reg and k[0] not in strangers): continue
                            mu = feats(k, repS, n_)
                            if len(mu): out[k[0]].append(scores16(m, T, nb, mu, SNR(k)))
                        return out
                    if ud is None: SC = collect()
                    else:
                        with untouched(ud): SC = collect()
                    def acc(r, t, meth):
                        key, dk = METH16[meth]; j = reg.index(t)
                        sc = np.concatenate([x[key][:, j] for x in SC[r]]); dd = np.concatenate([x[dk][:, j] for x in SC[r]])
                        return ((sc[:, None, None] >= TH[meth][None, :, None]) & (dd[:, None, None] <= RAD[dk][None, None, :])).mean(0).ravel()
                    for meth in METH16:
                        for c in reg:
                            if SC[SER[c]]: ACC16[(dname, sname, n_, meth, "GAR")].append(acc(SER[c], c, meth))
                        for h in strangers:
                            if not SC[h]: continue
                            for t in reg: ACC16[(dname, sname, n_, meth, "stranger -> any radio")].append(acc(h, t, meth))
                            if h in closest: ACC16[(dname, sname, n_, meth, "stranger -> its closest radio")].append(acc(h, closest[h], meth))
                        for hn, la in lookalike_new.items():
                            if SC[SER[la]]: ACC16[(dname, sname, n_, meth, "look-alike insider -> new radio")].append(acc(SER[la], S2I[hn], meth))
            except Exception as e:
                ERRS16.append((sname, n_, tuple(new), repr(e))); traceback.print_exc(limit=1)
rows = []
for (dname, sname, n_, meth, what), L in ACC16.items():
    for q, a in enumerate(np.mean(L, 0) * 100): rows.append(dict(data=dname, split=sname, packets=n_, method=meth, what=what, q=q, accepted=a))
E16 = pd.DataFrame(rows); E16.to_csv(os.path.join(WORK, "E16_new_verifiers.csv"))
print(f"E16 finished: {len(E16)} rows saved, {len(ERRS16)} folds failed", ERRS16[:3])

DATA = "UNTOUCHED" if HAS_UNTOUCHED else "development"
ATT = ["stranger -> any radio", "stranger -> its closest radio", "look-alike insider -> new radio"]
def curve16(d, meth, what, grid=np.arange(50, 100.5, 0.5)):
    """ROC-style frontier: lowest attack acceptance among all settings that keep GAR >= x"""
    g = d[(d.method == meth) & (d.what == "GAR")].set_index("q").accepted; a = d[(d.method == meth) & (d.what == what)].set_index("q").accepted
    q = sorted(set(g.index) & set(a.index)); g, a = g[q].values, a[q].values
    f = np.array([a[g >= x].min() if (g >= x).any() else np.nan for x in grid]); return grid, f
for sname in SPLITS16:
    for n_ in PACKETS16:
        d = E16[(E16.data == DATA) & (E16.split == sname) & (E16.packets == n_)]; out = {}
        for target in [90, 85, 80, 75]:
            for meth in METH16:
                row = {}
                for what in ATT:
                    g, a = curve16(d, meth, what, np.array([float(target)])); row[what] = a[0]
                out[(f"GAR >= {target} %", meth)] = row
        print(f"\n=== E16 [{DATA} | {sname} | {n_} packets] lowest attack acceptance (%) while keeping GAR >= target (lower = better; nan = GAR not reachable) ===")
        print(pd.DataFrame(out).T.round(2).to_string())
STY16 = {"M0 current (LDA posterior)": ("#5B7A99", "o", "-"), "A1 cohort likelihood ratio": ("#0E8C9B", "s", "-"),
         "A2 channel-robust LR": ("#E3A33B", "^", "-"), "C worst-pair (CVaR) metric": ("#C2453D", "D", "--")}
fig, axes = plt.subplots(len(SPLITS16), len(ATT), figsize=(15, 8.5))
for i, sname in enumerate(SPLITS16):
    d = E16[(E16.data == DATA) & (E16.split == sname) & (E16.packets == 512)]
    for j, what in enumerate(ATT):
        ax = axes[i, j]
        for meth in METH16:
            g, a = curve16(d, meth, what); col, mk, ls = STY16[meth]
            ax.plot(g, a, ls=ls, color=col, lw=2, label=meth)
        ax.set_title(f"{sname} — {what}", fontsize=11); ax.grid(alpha=0.3)
        if i == len(SPLITS16) - 1: ax.set_xlabel("real radios accepted, GAR (%)")
        if j == 0: ax.set_ylabel("attackers accepted (%)")
axes[0, 0].legend(fontsize=9, loc="upper left")
fig.suptitle(f"E16 — new verifiers vs current system ({DATA} data, 512 packets). Lower at the same GAR = better", fontsize=13)
fig.tight_layout(); fig.savefig(os.path.join(WORK, "E16_new_verifiers_chart.png"), dpi=150); plt.show()
