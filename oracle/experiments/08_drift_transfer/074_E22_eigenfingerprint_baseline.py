"""E22. BASELINE COMPARISON: RF EIGENFINGERPRINTS vs OUR DRIFT-SUBSPACE TRANSFER (same open-set protocol)

Stage E22 of the ORACLE authentication pipeline (stage 74 of 82 in run order).
Source: notebook cell(s) 104. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== E22. BASELINE COMPARISON: RF EIGENFINGERPRINTS vs OUR DRIFT-SUBSPACE TRANSFER (same open-set protocol) =====================
# Eigenfingerprints (Morge-Rollet et al., Sensors 2022): learn the MAIN subspace of the fingerprints by SVD/PCA on training data,
# project every signal onto it, model each device by its centroid (Gaussian), reject outliers by likelihood. Re-implemented here on the
# same 11 channel-free traits, with K = components explaining 95 % (or 99 %) of the training variance (fixed in advance).
# Ours: REMOVE the k = 3 distance-drift directions learned from the known radios (x~ = (I - V V^T) x), Ledoit-Wolf covariance.
#   "keep the main directions" (eigenfingerprints)  vs  "remove the drift directions" (ours)
# Everything else identical for every method: same full open set as E12/E18 (10 known train; 4 NEW radios enrolled from ONE recording;
# 2 STRANGERS never trained or registered), same scaler, same Gaussian posterior + distance gate, thresholds from validation of the
# known radios only, both splits, 256 / 512 packets, development + UNTOUCHED, compared at the usual operating point AND at the same GAR.
assert "M18" in globals() and "enroll" in globals() and "M21" in globals(), "run E18 and E21 first"
import copy, traceback
from collections import defaultdict
from tqdm import tqdm
from sklearn.covariance import LedoitWolf
import matplotlib.pyplot as plt
SNR = lambda k: float(INFO[k]["snr_db"])
HAS_UNTOUCHED = "untouched" in globals() and "FF_B" in globals()

class Eig(M18):
    """RF eigenfingerprints on the 11 traits: project onto the top-K principal subspace of the training windows"""
    def __init__(self, ks, n, var=0.95):
        self.n = n
        G = [(feats(kk, repS, n, max(1, n // 8)), kk) for kk in ks]; G = [(g, kk) for g, kk in G if len(g) and np.isfinite(SNR(kk))]
        X = np.concatenate([g for g, _ in G]); self.sc = StandardScaler().fit(X); Z = self.sc.transform(X); d = Z.shape[1]
        U, s, _ = np.linalg.svd((Z - Z.mean(0)).T, full_matrices=False); ev = s ** 2 / (s ** 2).sum()
        self.K = int(np.searchsorted(np.cumsum(ev), var) + 1); UK = U[:, :self.K]; self.Pp = UK @ UK.T
        Zr = [(self.sc.transform(g) @ self.Pp, S2I[kk[0]]) for g, kk in G]; self.cls = sorted({c for _, c in Zr}); self.b = np.zeros(d)
        self.a = {c: np.concatenate([z for z, cc in Zr if cc == c]).mean(0) for c in self.cls}
        R = np.concatenate([z - self.a[c] for z, c in Zr]); self.P = np.linalg.pinv(LedoitWolf().fit(R).covariance_)

VARIANTS22 = {"P0 plain LDA (your original)": lambda ks, n: M10(ks, n, False),
              "EIG eigenfingerprints, 95 % variance": lambda ks, n: Eig(ks, n, 0.95),
              "EIG eigenfingerprints, 99 % variance": lambda ks, n: Eig(ks, n, 0.99),
              "OURS drift-subspace transfer (k = 3)": lambda ks, n: M21(ks, n, 3)}
ACC22, KEIG, ERRS22 = defaultdict(list), [], []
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
                for vname, make in VARIANTS22.items():
                    m = make(known_keys, n_)
                    if isinstance(m, Eig): KEIG.append(dict(split=sname, packets=n_, variant=vname, K=m.K))
                    yv, Sv, Dv = m.run(val); kv = np.isin(yv, m.cls); yv, Sv, Dv = yv[kv], Sv[kv], Dv[kv]; iv = np.arange(len(yv))
                    mkv = np.zeros_like(Sv, bool); mkv[:, m.cls] = True; mkv[iv, yv] = False
                    TH = np.array([max(thr_for_far(Sv[mkv], f), np.nextafter(0, 1)) for f in FARS18]); RAD = np.quantile(Dv[iv, yv], GQ18)
                    for h in new: enroll(m, h, n_)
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
                            if v: ACC22[(dname, sname, n_, vname, what)].append(np.mean(v, 0))
                        add("GAR NEW radios", [(c, c) for c in ni]); add("GAR known radios", [(c, c) for c in ki])
                        add("stranger -> any radio", [(h, t) for h in si for t in reg]); add("stranger -> closest radio", list(close_str.items()))
                        add("known -> new radio", [(r, t) for r in ki for t in ni]); add("new -> new radio", [(r, t) for r in ni for t in ni if r != t])
                        add("look-alike -> new radio", [(look_new[t], t) for t in ni if t in look_new])
            except Exception as e:
                ERRS22.append((sname, n_, tuple(new), repr(e))); traceback.print_exc(limit=1)
rows = []
for (dname, sname, n_, vname, what), L in ACC22.items():
    M_ = np.mean(L, 0) * 100
    for i, f in enumerate(FARS18):
        for j, q in enumerate(GQ18): rows.append(dict(data=dname, split=sname, packets=n_, variant=vname, what=what, far=f, gate=q, accepted=M_[i, j]))
E22 = pd.DataFrame(rows); E22.to_csv(os.path.join(WORK, "E22_eigenfingerprint_baseline.csv"))
print(f"E22 finished: {len(E22)} rows saved, {len(ERRS22)} folds failed", ERRS22[:3])
print("\neigenfingerprint dimension K kept (median over folds):"); print(pd.DataFrame(KEIG).groupby(["variant", "split", "packets"]).K.median().to_string())
WHAT22 = ["GAR NEW radios", "GAR known radios", "stranger -> any radio", "stranger -> closest radio", "known -> new radio", "new -> new radio", "look-alike -> new radio"]
VN22 = list(VARIANTS22); DATA = "UNTOUCHED" if HAS_UNTOUCHED else "development"
for dname in (["UNTOUCHED"] if HAS_UNTOUCHED else []) + ["development"]:
    d = E22[(E22.data == dname) & (E22.far == 0.001) & (E22.gate == 0.99)]
    T = d.pivot_table(index=["split", "packets", "variant"], columns="what", values="accepted", sort=False)[WHAT22]
    print(f"\n=== E22 [{dname}] (a) USUAL OPERATING POINT (0.1 % val FAR, gate 99 %) — new radios from ONE recording (%) ===")
    print(T.reindex([(s, p, v) for s in SPLITS18 for p in PACKETS18 for v in VN22]).round(2).to_string())
def front22(d, v, what, x):
    g = d[(d.variant == v) & (d.what == "GAR NEW radios")].set_index(["far", "gate"]).accepted
    a = d[(d.variant == v) & (d.what == what)].set_index(["far", "gate"]).accepted
    idx = g.index.intersection(a.index); g, a = g[idx].values, a[idx].values
    return a[g >= x].min() if (g >= x).any() else np.nan
for sname in SPLITS18:
    for n_ in PACKETS18:
        d = E22[(E22.data == DATA) & (E22.split == sname) & (E22.packets == n_)]; out = {}
        for x in [85, 80, 75]:
            for v in VN22: out[(f"NEW-radio GAR >= {x} %", v)] = {w: front22(d, v, w, x) for w in WHAT22[2:]}
        print(f"\n=== E22 [{DATA} | {sname} | {n_} packets] (b) SAME GAR for NEW radios: lowest attack acceptance (%) (nan = GAR not reachable) ===")
        print(pd.DataFrame(out).T.round(2).to_string())
STY22 = {VN22[0]: ("#5B7A99", "-"), VN22[1]: ("#E3A33B", "-"), VN22[2]: ("#E3A33B", ":"), VN22[3]: ("#0E8C9B", "-")}
fig, axes = plt.subplots(2, 2, figsize=(13, 8.5)); grid = np.arange(60, 95.5, 0.5)
for i, sname in enumerate(SPLITS18):
    d = E22[(E22.data == DATA) & (E22.split == sname) & (E22.packets == 512)]
    for j, w in enumerate(["stranger -> closest radio", "look-alike -> new radio"]):
        ax = axes[i, j]
        for v in VN22:
            col, ls = STY22[v]; ax.plot(grid, [front22(d, v, w, x) for x in grid], color=col, ls=ls, lw=2.2, label=v)
        ax.set_title(f"{sname} — {w}", fontsize=11); ax.grid(alpha=0.3); ax.set_xlabel("new radios accepted, GAR (%)"); ax.set_ylabel("attackers accepted (%)")
axes[0, 0].legend(fontsize=9)
fig.suptitle(f"E22 — eigenfingerprints vs our drift-subspace transfer ({DATA} data, 512 packets). Lower at the same GAR = better", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(WORK, "E22_baseline_comparison.png"), dpi=150); plt.show()
