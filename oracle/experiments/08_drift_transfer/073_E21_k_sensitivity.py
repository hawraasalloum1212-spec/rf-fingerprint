"""E21. SENSITIVITY: HOW MANY DRIFT DIRECTIONS (k = 0 ... 5)?

Stage E21 of the ORACLE authentication pipeline (stage 73 of 82 in run order).
Source: notebook cell(s) 103. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== E21. SENSITIVITY: HOW MANY DRIFT DIRECTIONS (k = 0 ... 5)? =====================
# Final method (simplified after E18): learn the top-k distance-drift directions V_k from the KNOWN radios, remove them for every radio
# (x~ = (I - V_k V_k^T) x), Ledoit-Wolf covariance, no SNR slope (E18 showed it adds nothing). k = 0 means no transfer (= E18's P1).
# Same full open set as E12/E18 (10 known train; 4 new from ONE recording; 2 strangers never trained or registered), both splits,
# 256 / 512 packets, development + UNTOUCHED. A robust method should work for a RANGE of k, not only k = 3.
assert "M18" in globals() and "enroll" in globals(), "run E18 first (defines M18 and enroll)"
import copy, traceback
from collections import defaultdict
from tqdm import tqdm
from sklearn.covariance import LedoitWolf
import matplotlib.pyplot as plt
SNR = lambda k: float(INFO[k]["snr_db"])
HAS_UNTOUCHED = "untouched" in globals() and "FF_B" in globals()
KS21 = [0, 1, 2, 3, 4, 5]

class M21(M18):
    """drift-subspace transfer with k directions, no SNR slope"""
    def __init__(self, ks, n, k):
        self.n = n
        G = [(feats(kk, repS, n, max(1, n // 8)), kk) for kk in ks]; G = [(g, kk) for g, kk in G if len(g) and np.isfinite(SNR(kk))]
        X = np.concatenate([g for g, _ in G]); self.sc = StandardScaler().fit(X); d = X.shape[1]
        Zr = [(self.sc.transform(g), S2I[kk[0]]) for g, kk in G]; self.Pp = np.eye(d)
        if k > 0:
            rm = np.stack([z.mean(0) for z, _ in Zr]); lab = np.array([c for _, c in Zr])
            dev = np.stack([rm[i] - rm[lab == lab[i]].mean(0) for i in range(len(rm))])
            V = np.linalg.svd(dev - dev.mean(0), full_matrices=False)[2][:k].T; self.Pp = np.eye(d) - V @ V.T
        Zr = [(z @ self.Pp, c) for z, c in Zr]; self.cls = sorted({c for _, c in Zr}); self.b = np.zeros(d)
        self.a = {c: np.concatenate([z for z, cc in Zr if cc == c]).mean(0) for c in self.cls}
        R = np.concatenate([z - self.a[c] for z, c in Zr]); self.P = np.linalg.pinv(LedoitWolf().fit(R).covariance_)

ACC21, ERRS21 = defaultdict(list), []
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
                for kd in KS21:
                    m = M21(known_keys, n_, kd)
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
                            if v: ACC21[(dname, sname, n_, kd, what)].append(np.mean(v, 0))
                        add("GAR NEW radios", [(c, c) for c in ni]); add("GAR known radios", [(c, c) for c in ki])
                        add("stranger -> any radio", [(h, t) for h in si for t in reg]); add("stranger -> closest radio", list(close_str.items()))
                        add("known -> new radio", [(r, t) for r in ki for t in ni]); add("new -> new radio", [(r, t) for r in ni for t in ni if r != t])
                        add("look-alike -> new radio", [(look_new[t], t) for t in ni if t in look_new])
            except Exception as e:
                ERRS21.append((sname, n_, tuple(new), repr(e))); traceback.print_exc(limit=1)
rows = []
for (dname, sname, n_, kd, what), L in ACC21.items():
    M_ = np.mean(L, 0) * 100
    for i, f in enumerate(FARS18):
        for j, q in enumerate(GQ18): rows.append(dict(data=dname, split=sname, packets=n_, k=kd, what=what, far=f, gate=q, accepted=M_[i, j]))
E21 = pd.DataFrame(rows); E21.to_csv(os.path.join(WORK, "E21_k_sensitivity.csv"))
print(f"E21 finished: {len(E21)} rows saved, {len(ERRS21)} folds failed", ERRS21[:3])
WHAT21 = ["GAR NEW radios", "GAR known radios", "stranger -> any radio", "stranger -> closest radio", "known -> new radio", "new -> new radio", "look-alike -> new radio"]
DATA = "UNTOUCHED" if HAS_UNTOUCHED else "development"
d0 = E21[(E21.data == DATA) & (E21.far == 0.001) & (E21.gate == 0.99)]
print(f"\n=== E21 [{DATA}] (a) USUAL OPERATING POINT (0.1 % val FAR, gate 99 %) by number of drift directions k (%) ===")
print(d0.pivot_table(index=["split", "packets", "k"], columns="what", values="accepted")[WHAT21].round(2).to_string())
def front21(d, kd, what, x):
    g = d[(d.k == kd) & (d.what == "GAR NEW radios")].set_index(["far", "gate"]).accepted
    a = d[(d.k == kd) & (d.what == what)].set_index(["far", "gate"]).accepted
    idx = g.index.intersection(a.index); g, a = g[idx].values, a[idx].values
    return a[g >= x].min() if (g >= x).any() else np.nan
out = {}
for sname in SPLITS18:
    for n_ in PACKETS18:
        d = E21[(E21.data == DATA) & (E21.split == sname) & (E21.packets == n_)]
        for kd in KS21: out[(sname, n_, kd)] = {f"{w} @ GAR>=80": front21(d, kd, w, 80) for w in ["stranger -> closest radio", "look-alike -> new radio"]}
print(f"\n=== E21 [{DATA}] (b) SAME GAR (new radios >= 80 %): lowest attack acceptance (%) by k ===")
print(pd.DataFrame(out).T.round(2).to_string())
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
for (sname, n_), col in zip([(s, p) for s in SPLITS18 for p in PACKETS18], ["#0E8C9B", "#5B7A99", "#E3A33B", "#C2453D"]):
    x = d0[(d0.split == sname) & (d0.packets == n_)]
    for ax, w in zip(axes, ["GAR NEW radios", "stranger -> closest radio", "look-alike -> new radio"]):
        y = x[x.what == w].sort_values("k"); ax.plot(y.k, y.accepted, marker="o", color=col, lw=2, label=f"{sname}, {n_}")
for ax, t in zip(axes, ["new radios accepted (GAR, %)", "stranger -> its closest radio (%)", "look-alike -> new radio (%)"]):
    ax.set_title(t, fontsize=11); ax.set_xlabel("number of drift directions removed, k"); ax.set_xticks(KS21); ax.grid(alpha=0.3)
axes[0].legend(fontsize=8); fig.suptitle(f"E21 — sensitivity to k ({DATA} data, usual operating point). k = 0: no transfer", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(WORK, "E21_k_sensitivity.png"), dpi=150); plt.show()
print("\nThe method is robust if k = 1 ... 5 all improve on k = 0 and results change smoothly with k (no single lucky k).")
