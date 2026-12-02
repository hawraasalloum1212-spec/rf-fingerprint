"""E23. ESTABLISHED NUISANCE-COMPENSATION METHODS vs OURS, + a new combination (drift transfer + PLDA)

Stage E23 of the ORACLE authentication pipeline (stage 75 of 82 in run order).
Source: notebook cell(s) 105. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== E23. ESTABLISHED NUISANCE-COMPENSATION METHODS vs OURS, + a new combination (drift transfer + PLDA) =====================
# The closest established feature-space methods come from speaker verification, where "session" variation plays the role of our
# distance/channel variation. All re-implemented on the same 11 traits, same open-set protocol as E18/E22.
#   P0   plain LDA (your original)
#   WCCN within-class covariance normalisation (Ledoit-Wolf whitening, no projection) (= E18 P1)
#   NAP  nuisance attribute projection: remove the top-3 directions of ALL within-radio scatter (windows - radio mean)
#   OURS drift-subspace transfer: remove the top-3 directions of RECORDING-level drift (recording mean - radio mean)
#   PLDA two-covariance PLDA, session-aware:  x = mu + y_c + s + e,  y_c ~ N(0,B) identity, s ~ N(0,W_rec) recording/distance,
#        e ~ N(0,W_win) packet noise. Score = log-likelihood ratio  log p(x | enrolled c) - log p(x | some other radio):
#            p(x | c)     = N(x; mu + m_c, C_c + W_rec + W_win),  C_c = (B^-1 + R_c W_rec^-1)^-1,  m_c = C_c R_c W_rec^-1 (xbar_c - mu)
#            p(x | other) = N(x; mu, B + W_rec + W_win)        (R_c = number of enrollment recordings; a NEW radio has R_c = 1)
#        -> one-recording enrollment is handled in a principled way: the fewer recordings, the more the radio is pulled to the population
#   OURS+PLDA  NEW COMBINATION: remove the learned drift subspace first, then PLDA on what remains
# Same full open set (10 known train; 4 NEW from ONE recording; 2 STRANGERS never trained/registered), thresholds from validation of
# the known radios only, score threshold x distance gate grid, development + UNTOUCHED, usual operating point AND same-GAR frontier.
# Deep channel-invariant methods (contrastive / triplet / domain-adversarial) were already compared in P5; eigenfingerprints in E22.
assert "M18" in globals() and "enroll" in globals() and "M21" in globals(), "run E18 and E21 first"
import copy, traceback
from collections import defaultdict
from tqdm import tqdm
from sklearn.covariance import LedoitWolf
import matplotlib.pyplot as plt
SNR = lambda k: float(INFO[k]["snr_db"])
HAS_UNTOUCHED = "untouched" in globals() and "FF_B" in globals()

class NAP(M18):
    """nuisance attribute projection: top-k directions of all within-radio window scatter"""
    def __init__(self, ks, n, k=3):
        self.n = n; self.posterior = True
        G = [(feats(kk, repS, n, max(1, n // 8)), kk) for kk in ks]; G = [(g, kk) for g, kk in G if len(g) and np.isfinite(SNR(kk))]
        X = np.concatenate([g for g, _ in G]); self.sc = StandardScaler().fit(X); d = X.shape[1]
        Zr = [(self.sc.transform(g), S2I[kk[0]]) for g, kk in G]; cls = sorted({c for _, c in Zr})
        mu = {c: np.concatenate([z for z, cc in Zr if cc == c]).mean(0) for c in cls}
        W = np.concatenate([z - mu[c] for z, c in Zr]); V = np.linalg.svd(W - W.mean(0), full_matrices=False)[2][:k].T
        self.Pp = np.eye(d) - V @ V.T; self.b = np.zeros(d); self.cls = cls
        Zr = [(z @ self.Pp, c) for z, c in Zr]; self.a = {c: np.concatenate([z for z, cc in Zr if cc == c]).mean(0) for c in cls}
        R = np.concatenate([z - self.a[c] for z, c in Zr]); self.P = np.linalg.pinv(LedoitWolf().fit(R).covariance_)

class PLDA:
    """session-aware two-covariance PLDA (optionally after removing the learned drift subspace); score = LLR"""
    def __init__(self, ks, n, drift=False):
        self.n = n; self.posterior = False
        G = [(feats(kk, repS, n, max(1, n // 8)), kk) for kk in ks]; G = [(g, kk) for g, kk in G if len(g) and np.isfinite(SNR(kk))]
        X = np.concatenate([g for g, _ in G]); self.sc = StandardScaler().fit(X); d = X.shape[1]
        if drift:
            m21 = M21(ks, n, 3); self.sc = m21.sc; ev, evec = np.linalg.eigh(m21.Pp); self.Q = evec[:, ev > 0.5]
        else: self.Q = np.eye(d)
        Zr = [(self.sc.transform(g) @ self.Q, S2I[kk[0]]) for g, kk in G]; self.cls = sorted({c for _, c in Zr})
        rm = {}; [rm.setdefault(c, []).append(z.mean(0)) for z, c in Zr]
        cm = {c: np.mean(v, 0) for c, v in rm.items()}; self.mu = np.mean(list(cm.values()), 0); q = self.Q.shape[1]
        self.Wwin = LedoitWolf().fit(np.concatenate([z - z.mean(0) for z, _ in Zr])).covariance_
        self.Wrec = LedoitWolf().fit(np.stack([r - cm[c] for c, v in rm.items() for r in v])).covariance_
        B = np.cov(np.stack(list(cm.values())) - self.mu, rowvar=False); self.B = B + 1e-3 * np.trace(B) / q * np.eye(q)
        S0 = self.B + self.Wrec + self.Wwin; self.P0 = np.linalg.inv(S0); self.ld0 = np.linalg.slogdet(S0)[1]
        self.pred = {}
        for c, v in rm.items(): self._post(c, np.mean(v, 0), len(v))
    def _post(self, c, xbar, R):
        iW = np.linalg.inv(self.Wrec); C = np.linalg.inv(np.linalg.inv(self.B) + R * iW); mc = C @ (R * iW) @ (xbar - self.mu)
        S = C + self.Wrec + self.Wwin; self.pred[c] = (self.mu + mc, np.linalg.inv(S), np.linalg.slogdet(S)[1])
    def enroll_plda(self, h):
        ks = [k for k in keys([26], (1,)) if k[0] == h and np.isfinite(SNR(k))]
        G = [feats(k, repS, self.n, max(1, self.n // 8)) for k in ks]; G = [g for g in G if len(g)]
        if not G: return False
        self._post(S2I[h], np.mean([(self.sc.transform(g) @ self.Q).mean(0) for g in G], 0), len(G)); self.cls = sorted(set(self.cls) | {S2I[h]}); return True
    def run(self, ds):
        Y, S, D = [], [], []
        for k in keys(ds):
            Qw = feats(k, repS, self.n)
            if not len(Qw) or not np.isfinite(SNR(k)): continue
            z = self.sc.transform(Qw) @ self.Q; d0 = z - self.mu; l0 = -0.5 * (np.einsum("ni,ij,nj->n", d0, self.P0, d0) + self.ld0)
            ss = np.full((len(z), len(SER)), -np.inf); dd = np.full((len(z), len(SER)), np.inf)
            for c in self.cls:
                m, Pc, ldc = self.pred[c]; df = z - m; d2 = np.einsum("ni,ij,nj->n", df, Pc, df)
                ss[:, c] = -0.5 * (d2 + ldc) - l0; dd[:, c] = d2
            S.append(ss); D.append(dd); Y.append(np.full(len(z), S2I[k[0]]))
        return np.concatenate(Y), np.concatenate(S), np.concatenate(D)

def enroll23(m, h, n): return m.enroll_plda(h) if isinstance(m, PLDA) else enroll(m, h, n)
VARIANTS23 = {"P0 plain LDA (your original)": lambda ks, n: M10(ks, n, False),
              "WCCN within-class whitening (no projection)": lambda ks, n: M18(ks, n, "none", "none"),
              "NAP nuisance projection (all within-radio scatter, k = 3)": lambda ks, n: NAP(ks, n, 3),
              "OURS drift-subspace transfer (recording-level drift, k = 3)": lambda ks, n: M21(ks, n, 3),
              "PLDA session-aware two-covariance": lambda ks, n: PLDA(ks, n, False),
              "OURS + PLDA (new combination)": lambda ks, n: PLDA(ks, n, True)}
ACC23, ERRS23 = defaultdict(list), []
for sname, (gal, val, tst) in SPLITS18.items():
    for n_ in PACKETS18:
        for new, strangers in tqdm(FOLDS18, desc=f"{sname[:5]} | {n_}"):
            try:
                known_keys = [k for k in keys(gal) if k[0] not in set(new) | set(strangers)]
                ref = M10(known_keys, n_, True); [enroll(ref, h, n_) for h in new]; reg = list(ref.cls)   # attack labels only
                dist = lambda u, v: float((ref.a[u] - ref.a[v]) @ ref.P @ (ref.a[u] - ref.a[v]))
                look_new = {S2I[h]: min((o for o in reg if o != S2I[h]), key=lambda o: dist(S2I[h], o)) for h in new if S2I[h] in reg}
                close_str = {}
                for h in strangers:
                    G = [(feats(k, repS, n_, max(1, n_ // 8)), k) for k in keys(gal) if k[0] == h and np.isfinite(SNR(k))]; G = [(g, k) for g, k in G if len(g)]
                    if G:
                        ah = np.stack([(ref.sc.transform(g) @ ref.Pp).mean(0) for g, _ in G]).mean(0) - ref.b * np.mean([SNR(k) for _, k in G])
                        close_str[S2I[h]] = min(reg, key=lambda c: float((ah - ref.a[c]) @ ref.P @ (ah - ref.a[c])))
                ni = [S2I[h] for h in new if S2I[h] in reg]; si = [S2I[h] for h in strangers]; ki = [c for c in reg if c not in ni]
                for vname, make in VARIANTS23.items():
                    m = make(known_keys, n_); post = getattr(m, "posterior", True)
                    yv, Sv, Dv = m.run(val); kv = np.isin(yv, m.cls); yv, Sv, Dv = yv[kv], Sv[kv], Dv[kv]; iv = np.arange(len(yv))
                    mkv = np.zeros_like(Sv, bool); mkv[:, m.cls] = True; mkv[iv, yv] = False
                    TH = np.array([max(thr_for_far(Sv[mkv], f), np.nextafter(0, 1)) if post else thr_for_far(Sv[mkv], f) for f in FARS18])
                    RAD = np.quantile(Dv[iv, yv], GQ18)
                    for h in new: enroll23(m, h, n_)
                    datas = [("development", None)] + ([("UNTOUCHED", tst)] if HAS_UNTOUCHED else [])
                    for dname, ud in datas:
                        if ud is None: yt, St, Dt = m.run(tst)
                        else:
                            with untouched(ud): yt, St, Dt = m.run(tst)
                        def acc(r, t):
                            w = yt == r
                            if not w.any() or t not in m.cls: return None
                            return ((St[w, t][:, None, None] >= TH[None, :, None]) & (Dt[w, t][:, None, None] <= RAD[None, None, :])).mean(0)
                        def add(what, pairs):
                            v = [acc(r, t) for r, t in pairs]; v = [x for x in v if x is not None]
                            if v: ACC23[(dname, sname, n_, vname, what)].append(np.mean(v, 0))
                        add("GAR NEW radios", [(c, c) for c in ni]); add("GAR known radios", [(c, c) for c in ki])
                        add("stranger -> any radio", [(h, t) for h in si for t in reg]); add("stranger -> closest radio", list(close_str.items()))
                        add("known -> new radio", [(r, t) for r in ki for t in ni]); add("new -> new radio", [(r, t) for r in ni for t in ni if r != t])
                        add("look-alike -> new radio", [(look_new[t], t) for t in ni if t in look_new])
            except Exception as e:
                ERRS23.append((sname, n_, tuple(new), repr(e))); traceback.print_exc(limit=1)
rows = []
for (dname, sname, n_, vname, what), L in ACC23.items():
    M_ = np.mean(L, 0) * 100
    for i, f in enumerate(FARS18):
        for j, q in enumerate(GQ18): rows.append(dict(data=dname, split=sname, packets=n_, variant=vname, what=what, far=f, gate=q, accepted=M_[i, j]))
E23 = pd.DataFrame(rows); E23.to_csv(os.path.join(WORK, "E23_nuisance_baselines_plda.csv"))
print(f"E23 finished: {len(E23)} rows saved, {len(ERRS23)} folds failed", ERRS23[:3])
WHAT23 = ["GAR NEW radios", "GAR known radios", "stranger -> any radio", "stranger -> closest radio", "known -> new radio", "new -> new radio", "look-alike -> new radio"]
VN23 = list(VARIANTS23); DATA = "UNTOUCHED" if HAS_UNTOUCHED else "development"
for dname in (["UNTOUCHED"] if HAS_UNTOUCHED else []) + ["development"]:
    d = E23[(E23.data == dname) & (E23.far == 0.001) & (E23.gate == 0.99)]
    T = d.pivot_table(index=["split", "packets", "variant"], columns="what", values="accepted", sort=False)[WHAT23]
    print(f"\n=== E23 [{dname}] (a) USUAL OPERATING POINT (0.1 % val FAR, gate 99 %) — new radios from ONE recording (%) ===")
    print(T.reindex([(s, p, v) for s in SPLITS18 for p in PACKETS18 for v in VN23]).round(2).to_string())
def front23(d, v, what, x):
    g = d[(d.variant == v) & (d.what == "GAR NEW radios")].set_index(["far", "gate"]).accepted
    a = d[(d.variant == v) & (d.what == what)].set_index(["far", "gate"]).accepted
    idx = g.index.intersection(a.index); g, a = g[idx].values, a[idx].values
    return a[g >= x].min() if (g >= x).any() else np.nan
for sname in SPLITS18:
    for n_ in PACKETS18:
        d = E23[(E23.data == DATA) & (E23.split == sname) & (E23.packets == n_)]; out = {}
        for x in [85, 80, 75]:
            for v in VN23: out[(f"NEW-radio GAR >= {x} %", v)] = {w: front23(d, v, w, x) for w in WHAT23[2:]}
        print(f"\n=== E23 [{DATA} | {sname} | {n_} packets] (b) SAME GAR for NEW radios: lowest attack acceptance (%) (nan = GAR not reachable) ===")
        print(pd.DataFrame(out).T.round(2).to_string())
COL23 = ["#5B7A99", "#9FC9CF", "#E3A33B", "#0E8C9B", "#8E6BB0", "#C2453D"]
fig, axes = plt.subplots(2, 2, figsize=(13, 8.5)); grid = np.arange(60, 97.5, 0.5)
for i, sname in enumerate(SPLITS18):
    d = E23[(E23.data == DATA) & (E23.split == sname) & (E23.packets == 512)]
    for j, w in enumerate(["stranger -> closest radio", "look-alike -> new radio"]):
        ax = axes[i, j]
        for v, col in zip(VN23, COL23): ax.plot(grid, [front23(d, v, w, x) for x in grid], color=col, lw=2.2, ls="--" if "PLDA" in v else "-", label=v)
        ax.set_title(f"{sname} — {w}", fontsize=11); ax.grid(alpha=0.3); ax.set_xlabel("new radios accepted, GAR (%)"); ax.set_ylabel("attackers accepted (%)")
axes[0, 0].legend(fontsize=8)
fig.suptitle(f"E23 — established nuisance compensation vs ours ({DATA} data, 512 packets). Lower at the same GAR = better", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(WORK, "E23_nuisance_baselines.png"), dpi=150); plt.show()
