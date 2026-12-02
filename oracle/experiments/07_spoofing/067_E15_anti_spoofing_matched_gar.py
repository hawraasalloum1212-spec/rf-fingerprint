"""E15. ANTI-SPOOFING, ROUND 2: OSCILLATOR WANDER + TRAIT CO-MOVEMENT, compared AT THE SAME GAR

Stage E15 of the ORACLE authentication pipeline (stage 67 of 82 in run order).
Source: notebook cell(s) 97. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== E15. ANTI-SPOOFING, ROUND 2: OSCILLATOR WANDER + TRAIT CO-MOVEMENT, compared AT THE SAME GAR =====================
# Same open set and spoofing as E13/E14 (10 known radios train; 4 new radios registered from ONE recording; 2 strangers never trained or
# registered; spoof = shift chosen traits to the target's eavesdropped averages). Two new checks that a constant shift CANNOT change:
#   WANDER (Allan deviation): how much each trait drifts between blocks of 4 / 16 / 64 packets inside the window. Slow drift comes from
#       the radio's own oscillator / mixer / amplifier; adding a constant does not change it, and an attacker cannot make its
#       hardware MORE stable than it is.
#   CO-MOVEMENT: the correlation between every pair of the 11 traits across the packets of the window (e.g. IQ and LO move together
#       because they come from the same mixer). Shifting averages does not change how traits move together.
# Each check: SNR-aware reference ref_c(s) = a_c + b*SNR, LedoitWolf covariance, radius from GENUINE validation windows of the known
# radios only. FAIR COMPARISON: every check is compared with simply making the main gate STRICTER, at the same GAR.
# A check is only useful if, at the same GAR, it accepts FEWER spoofers than the stricter gate.
assert "M10" in globals(), "run E10 (v2) first (defines M10)"
import copy, traceback
from collections import defaultdict
from tqdm import tqdm
from sklearn.covariance import LedoitWolf
import matplotlib.pyplot as plt
SNR = lambda k: float(INFO[k]["snr_db"])
HAS_UNTOUCHED = "untouched" in globals() and "FF_B" in globals()
fs_, sl_ = REPS[repS]; assert fs_ == "cf2", REPS[repS]
NAMES = list(CF2_NAMES) if sl_ is None else list(np.array(CF2_NAMES)[sl_]); NT = len(NAMES)
COL_CFO = [j for j, nm in enumerate(NAMES) if nm.startswith("cfo")]
COL_IQLO = [j for j, nm in enumerate(NAMES) if nm.startswith("iq") or nm.startswith("lo_")]
COL_ALL = list(range(NT))
LEVELS15 = [("L0 no spoof", [], 0.0), ("L1 fake CFO", COL_CFO, 1.0), ("L1b fake IQ + LO", COL_IQLO, 1.0),
            ("L2 fake CFO + IQ + LO", COL_CFO + COL_IQLO, 1.0), ("L3 copy all, alpha 0.5", COL_ALL, 0.5), ("L3 copy all, alpha 1", COL_ALL, 1.0)]
SPLITS15 = {"paper split": ([2, 14, 26, 50, 62], [38], [8, 20, 32, 44, 56]), "confirmation split": ([8, 26, 44, 62], [32], [14, 20, 38, 50, 56])}
PACKETS15, TAUS = [256, 512], [4, 16, 64]
QS = np.array([0.99, 0.97, 0.95, 0.90, 0.85, 0.80, 0.70, 0.60])          # strictness: share of genuine VALIDATION windows that pass
IU = np.triu_indices(NT, 1)
FOLDS15 = []
for sd in range(5):
    perm = list(np.array(SER)[np.random.default_rng(100 + sd).permutation(len(SER))])          # same partitions as E12-E14
    for j in range(0, len(SER), 4):
        FOLDS15.append((perm[j:j + 4], [perm[(j + 4 + t) % len(SER)] for t in range(2)]))

def packets_of(k):
    A = FF[k][fs_].astype(np.float64); return A if sl_ is None else A[:, sl_]

def win_all(k, n, stride=None):
    """per window: average of each trait | log Allan deviation at TAUS (wander) | Fisher-z correlation of every trait pair"""
    A = packets_of(k); stride = stride or n; st = np.arange(0, len(A) - n + 1, stride)
    MU, WD, CO = [], [], []
    for s0 in st:
        X = A[s0:s0 + n]; MU.append(X.mean(0)); w = []
        for t in TAUS:
            m_ = n // t; B = X[:m_ * t].reshape(m_, t, NT).mean(1); w.append(0.5 * np.log(0.5 * np.mean(np.diff(B, axis=0) ** 2, 0) + 1e-30))
        WD.append(np.concatenate(w))
        sd_ = X.std(0); Xc = (X - X.mean(0)) / np.where(sd_ > 0, sd_, 1); C = (Xc.T @ Xc) / n
        CO.append(np.arctanh(np.clip(C[IU], -0.999, 0.999)))
    z = lambda L, d: np.array(L) if L else np.zeros((0, d))
    return z(MU, NT), z(WD, NT * len(TAUS)), z(CO, len(IU[0]))

class Ref2:
    """SNR-aware reference on one statistic (index 1 = wander, 2 = co-movement): a_c + b*SNR, LedoitWolf residual covariance"""
    def __init__(self, stats, idx):
        G = [(st[idx], c, s) for st, c, s in stats if len(st[idx])]; self.idx = idx
        self.sc = StandardScaler().fit(np.concatenate([g for g, _, _ in G])); Zr = [(self.sc.transform(g), c, s) for g, c, s in G]
        cls = sorted({c for _, c, _ in Zr})
        per = {c: (np.stack([z.mean(0) for z, cc, _ in Zr if cc == c]), np.array([s for _, cc, s in Zr if cc == c])) for c in cls}
        num = sum(((s - s.mean())[:, None] * (M - M.mean(0))).sum(0) for M, s in per.values()); den = sum(((s - s.mean()) ** 2).sum() for _, s in per.values())
        self.b = num / max(den, 1e-12); self.a = {c: M.mean(0) - self.b * s.mean() for c, (M, s) in per.items()}
        R = np.concatenate([z - (self.a[c] + self.b * s) for z, c, s in Zr]); self.P = np.linalg.pinv(LedoitWolf().fit(R).covariance_)
    def add(self, c, stats):
        G = [(st[self.idx], s) for st, s in stats if len(st[self.idx])]
        if not G: return False
        zm = np.stack([self.sc.transform(g).mean(0) for g, _ in G]); s = np.array([s for _, s in G])
        self.a[c] = zm.mean(0) - self.b * s.mean(); return True
    def d2(self, X, s, c):
        df = self.sc.transform(X) - (self.a[c] + self.b * s); return np.einsum("ni,ij,nj->n", df, self.P, df)

def avg_fp(m, n, ks):
    G = [(feats(k, repS, n, max(1, n // 8)), k) for k in ks]; G = [(g, k) for g, k in G if len(g) and np.isfinite(SNR(k))]
    if not G: return None
    zm = np.stack([(m.sc.transform(g) @ m.Pp).mean(0) for g, _ in G]); s = np.array([SNR(k) for _, k in G])
    return zm.mean(0) - m.b * s.mean()

def raw_mean(h, gal):
    A = [packets_of(k) for k in keys(gal) if k[0] == h and len(FF[k][fs_])]
    return np.mean([a.mean(0) for a in A], 0) if A else None

def decide15(m, Wr, Cr, mu, wd, co, s, t, tau, RQ, WQ, CQ):
    """acceptance per window for every strictness level q (columns), per method"""
    Z = m.sc.transform(mu) @ m.Pp; M = np.stack([m.a[c] + m.b * s for c in m.cls]); df = Z[:, None] - M[None]
    d2 = np.einsum("nci,ij,ncj->nc", df, m.P, df); L = -0.5 * d2; L -= L.max(1, keepdims=True); p = np.exp(L); p /= p.sum(1, keepdims=True)
    j = m.cls.index(t); base = (p[:, j] >= tau)[:, None]; dm = d2[:, j][:, None]; g99 = base & (dm <= RQ[0])
    okW = Wr.d2(wd, s, t)[:, None] <= WQ[None]; okC = Cr.d2(co, s, t)[:, None] <= CQ[None]
    return {"stricter gate only (baseline)": base & (dm <= RQ[None]), "gate + wander check": g99 & okW,
            "gate + co-movement check": g99 & okC, "gate + both checks": g99 & okW & okC}

ACC, ERRS15 = defaultdict(list), []
for sname, (gal, val, tst) in SPLITS15.items():
    for n_ in PACKETS15:
        for new, strangers in tqdm(FOLDS15, desc=f"{sname[:5]} | {n_}"):
            try:
                known_keys = [k for k in keys(gal) if k[0] not in set(new) | set(strangers)]
                base = M10(known_keys, n_, True)
                tr = [(win_all(k, n_, max(1, n_ // 8)), S2I[k[0]], SNR(k)) for k in known_keys if np.isfinite(SNR(k))]
                Wr, Cr = Ref2(tr, 1), Ref2(tr, 2)
                yv, Sv, Dv = base.run(val); kv = np.isin(yv, base.cls); yv, Sv, Dv = yv[kv], Sv[kv], Dv[kv]; iv = np.arange(len(yv))
                mkv = np.zeros_like(Sv, bool); mkv[:, base.cls] = True; mkv[iv, yv] = False
                tau = thr_for_far(Sv[mkv], 0.001); tau = tau if tau > 0 else np.nextafter(0, 1); RQ = np.quantile(Dv[iv, yv], QS)
                dw, dc = [], []                                                    # check radii from GENUINE validation windows only
                for k in keys(val):
                    c = S2I[k[0]]
                    if c not in base.cls or not np.isfinite(SNR(k)): continue
                    _, wd, co = win_all(k, n_)
                    if len(wd): dw.append(Wr.d2(wd, SNR(k), c)); dc.append(Cr.d2(co, SNR(k), c))
                WQ, CQ = np.quantile(np.concatenate(dw), QS), np.quantile(np.concatenate(dc), QS)
                m = copy.deepcopy(base)
                for h in new:
                    ks1 = [k for k in keys([26], (1,)) if k[0] == h and np.isfinite(SNR(k))]
                    a_ = avg_fp(m, n_, ks1); st1 = [(win_all(k, n_, max(1, n_ // 8)), SNR(k)) for k in ks1]
                    if a_ is not None and Wr.add(S2I[h], st1) and Cr.add(S2I[h], st1): m.a[S2I[h]] = a_; m.cls = sorted(set(m.cls) | {S2I[h]})
                reg = list(m.cls); MU = {c: raw_mean(SER[c], gal) for c in reg}
                datas = [("development", None)] + ([("UNTOUCHED", tst)] if HAS_UNTOUCHED else [])
                for dname, ud in datas:
                    def windows(h):
                        W = []
                        for k in [k for k in keys(tst) if k[0] == h]:
                            if not np.isfinite(SNR(k)): continue
                            mu, wd, co = win_all(k, n_)
                            if len(mu): W.append((mu, wd, co, SNR(k)))
                        return W
                    if ud is None: WIN = {h: windows(h) for h in [SER[c] for c in reg] + list(strangers)}
                    else:
                        with untouched(ud): WIN = {h: windows(h) for h in [SER[c] for c in reg] + list(strangers)}
                    for c in reg:                                                   # GAR: real radios claiming themselves
                        if not WIN[SER[c]]: continue
                        res = [decide15(m, Wr, Cr, mu, wd, co, s, c, tau, RQ, WQ, CQ) for mu, wd, co, s in WIN[SER[c]]]
                        for meth in res[0]:
                            ACC[(dname, sname, n_, meth, "GAR", "new" if SER[c] in new else "known", False)].append(np.concatenate([x[meth] for x in res]).mean(0))
                    for h in strangers:                                             # spoofing strangers
                        mu_h = raw_mean(h, gal); a_h = avg_fp(m, n_, [k for k in keys(gal) if k[0] == h])
                        if mu_h is None or a_h is None or not WIN[h]: continue
                        closest = min(reg, key=lambda c: float((a_h - m.a[c]) @ m.P @ (a_h - m.a[c])))   # labelling only
                        for lname, cols, alpha in LEVELS15:
                            for t in reg:
                                if MU[t] is None: continue
                                delta = np.zeros(NT); delta[cols] = alpha * (MU[t] - mu_h)[cols]
                                res = [decide15(m, Wr, Cr, mu + delta, wd, co, s, t, tau, RQ, WQ, CQ) for mu, wd, co, s in WIN[h]]
                                for meth in res[0]:
                                    v = np.concatenate([x[meth] for x in res]).mean(0)
                                    ACC[(dname, sname, n_, meth, "spoof", lname, False)].append(v)
                                    if t == closest: ACC[(dname, sname, n_, meth, "spoof", lname, True)].append(v)
            except Exception as e:
                ERRS15.append((sname, n_, tuple(new), repr(e))); traceback.print_exc(limit=1)
rows = []
for (dname, sname, n_, meth, kind, what, cl), L in ACC.items():
    v = np.mean(L, 0) * 100
    for q, a in zip(QS, v): rows.append(dict(data=dname, split=sname, packets=n_, method=meth, kind=kind, what=what, closest=cl, q=q, accepted=a))
E15 = pd.DataFrame(rows); E15.to_csv(os.path.join(WORK, "E15_antispoofing_matched.csv"))
print(f"E15 finished: {len(E15)} rows saved, {len(ERRS15)} folds failed", ERRS15[:3])

# ---------- matched-GAR table: spoof acceptance of each method interpolated at the SAME GAR ----------
METH = ["stricter gate only (baseline)", "gate + wander check", "gate + co-movement check", "gate + both checks"]
LV = [l for l, _, _ in LEVELS15]
def curve(d, meth, what, closest=False):
    g = d[(d.method == meth) & (d.kind == "GAR")].groupby("q").accepted.mean()             # GAR = mean of known and new radios
    a = d[(d.method == meth) & (d.kind == "spoof") & (d.what == what) & (d.closest == closest)].set_index("q").accepted
    q = sorted(set(g.index) & set(a.index)); return g[q].values, a[q].values
DATA = "UNTOUCHED" if HAS_UNTOUCHED else "development"
for sname in SPLITS15:
    for n_ in PACKETS15:
        d = E15[(E15.data == DATA) & (E15.split == sname) & (E15.packets == n_)]
        for cl in [False, True]:
            out = {}
            for meth in METH[1:]:
                for qi in [0.99, 0.95, 0.90]:
                    row = {}
                    for lv in LV:
                        g, a = curve(d, meth, lv, cl); gb, ab = curve(d, METH[0], lv, cl); o = np.argsort(gb)
                        ix = sorted(QS).index(qi); gq = g[ix] if len(g) == len(QS) else np.nan; aq = a[ix] if len(a) == len(QS) else np.nan
                        ab_ = np.interp(gq, gb[o], ab[o]) if np.isfinite(gq) and gb.min() <= gq <= gb.max() else np.nan
                        row["GAR"] = round(float(gq), 1); row[lv] = f"{aq:.2f} vs {ab_:.2f}"
                    out[(meth, f"check passes {qi*100:g} % of genuine val")] = row
            print(f"\n=== E15 [{DATA} | {sname} | {n_} packets] spoofing stranger accepted (%): CHECK vs STRICTER GATE AT THE SAME GAR — "
                  f"{'claiming its CLOSEST radio' if cl else 'average target'} (nan = baseline cannot reach that GAR) ===")
            print(pd.DataFrame(out).T.to_string())
print("\nread 'a vs b': a = with the check, b = just a stricter gate at the SAME GAR. The check helps only if a < b.")

# ---------- chart: spoof acceptance vs GAR (lower-right is better) ----------
SHOW = ["L1b fake IQ + LO", "L2 fake CFO + IQ + LO", "L3 copy all, alpha 1"]
STY = {"stricter gate only (baseline)": ("#5B7A99", "o", "-"), "gate + wander check": ("#0E8C9B", "s", "-"),
       "gate + co-movement check": ("#E3A33B", "^", "-"), "gate + both checks": ("#C2453D", "D", "--")}
fig, axes = plt.subplots(len(SPLITS15), len(SHOW), figsize=(15, 8.5), sharex=True)
for i, sname in enumerate(SPLITS15):
    d = E15[(E15.data == DATA) & (E15.split == sname) & (E15.packets == 512)]
    for j, lv in enumerate(SHOW):
        ax = axes[i, j]
        for meth in METH:
            g, a = curve(d, meth, lv); o = np.argsort(g); col, mk, ls = STY[meth]
            ax.plot(g[o], a[o], marker=mk, ls=ls, color=col, lw=2, ms=5, label=meth)
        ax.set_title(f"{sname} — {lv}", fontsize=11); ax.grid(alpha=0.3)
        if i == len(SPLITS15) - 1: ax.set_xlabel("real radios accepted, GAR (%)")
        if j == 0: ax.set_ylabel("spoofing strangers accepted (%)")
axes[0, 0].legend(fontsize=9, loc="upper left")
fig.suptitle(f"E15 — anti-spoofing checks vs simply a stricter gate ({DATA} data, 512 packets). Lower at the same GAR = better", fontsize=13)
fig.tight_layout(); fig.savefig(os.path.join(WORK, "E15_antispoofing_chart.png"), dpi=150); plt.show()
print("\nHow to read: each line moves left as the check gets stricter. If a coloured line lies BELOW the grey-blue baseline at the same GAR,"
      "\nthat check blocks spoofers better than just tightening the gate. If the lines overlap, the check adds nothing.")
