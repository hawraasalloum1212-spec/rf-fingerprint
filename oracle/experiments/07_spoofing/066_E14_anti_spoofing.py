"""E14. ANTI-SPOOFING DEFENSES: checks a spoofer cannot pass by copying the target's AVERAGE traits

Stage E14 of the ORACLE authentication pipeline (stage 66 of 82 in run order).
Source: notebook cell(s) 96. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== E14. ANTI-SPOOFING DEFENSES: checks a spoofer cannot pass by copying the target's AVERAGE traits =====================
# Same open set and spoofing levels as E13 (10 known radios train; 4 new radios registered from ONE recording; 2 strangers never trained
# or registered; spoof = shift chosen traits toward the target's eavesdropped averages). Two extra checks, BOTH set on genuine validation
# windows of the known radios only (99 % of real signals pass each), never on any attacker:
#   HARD-TRAIT check: distance to the claimed radio using only the traits that software cannot easily fake
#       (clock drift, amplifier compression, phase noise, pilot amplitude drift). CFO / IQ / LO spoofs leave these untouched.
#   JITTER check: how much each trait WOBBLES from packet to packet inside the window (log std of each of the 11 traits).
#       Shifting a trait moves its average but not its wobble, and adding noise can only INCREASE a wobble, never reduce it,
#       so an attacker cannot make its oscillator / amplifier as stable as a more stable target.
# Both use the same SNR-aware reference as the main system: ref_c(s) = a_c + b * SNR (shared slope b), LedoitWolf residual covariance.
# Defenses: D0 = final system (M0 + gate) | D1 = D0 + hard-trait check | D2 = D0 + jitter check | D3 = D0 + both.
# Reported: GAR of known and new radios (the cost) and stranger spoof acceptance per level (the benefit), development + UNTOUCHED.
assert "M10" in globals(), "run E10 (v2) first (defines M10)"
import copy, traceback
from tqdm import tqdm
from sklearn.covariance import LedoitWolf
SNR = lambda k: float(INFO[k]["snr_db"])
HAS_UNTOUCHED = "untouched" in globals() and "FF_B" in globals()
fs_, sl_ = REPS[repS]; assert fs_ == "cf2", REPS[repS]
NAMES = list(CF2_NAMES) if sl_ is None else list(np.array(CF2_NAMES)[sl_])
COL_CFO = [j for j, nm in enumerate(NAMES) if nm.startswith("cfo")]
COL_IQLO = [j for j, nm in enumerate(NAMES) if nm.startswith("iq") or nm.startswith("lo_")]
COL_ALL = list(range(len(NAMES))); COL_HARD = [j for j in COL_ALL if j not in COL_CFO + COL_IQLO]
print("hard-to-fake traits:", [NAMES[j] for j in COL_HARD])
LEVELS = [("L0 no spoof", [], 0.0), ("L1 fake CFO", COL_CFO, 1.0), ("L1b fake IQ + LO only", COL_IQLO, 1.0),
          ("L2 fake CFO + IQ + LO", COL_CFO + COL_IQLO, 1.0)] + [(f"L3 copy all traits, alpha {a:g}", COL_ALL, a) for a in [0.25, 0.5, 0.75, 1.0]]
SPLITS14 = {"paper split": ([2, 14, 26, 50, 62], [38], [8, 20, 32, 44, 56]), "confirmation split": ([8, 26, 44, 62], [32], [14, 20, 38, 50, 56])}
PACKETS14 = [256, 512]
FOLDS14 = []
for sd in range(5):
    perm = list(np.array(SER)[np.random.default_rng(100 + sd).permutation(len(SER))])          # same partitions as E12 / E13
    for j in range(0, len(SER), 4):
        FOLDS14.append((perm[j:j + 4], [perm[(j + 4 + t) % len(SER)] for t in range(2)]))

def win_stats(k, n, stride=None):
    """per window: average of each trait (= feats) and log packet-to-packet std of each trait"""
    A = FF[k][fs_].astype(np.float64); A = A if sl_ is None else A[:, sl_]; stride = stride or n
    s = np.arange(0, len(A) - n + 1, stride)
    if not len(s): return np.zeros((0, A.shape[1])), np.zeros((0, A.shape[1]))
    m0 = A.mean(0); B = A - m0
    c1 = np.r_[np.zeros((1, B.shape[1])), np.cumsum(B, 0)]; c2 = np.r_[np.zeros((1, B.shape[1])), np.cumsum(B ** 2, 0)]
    mu = (c1[s + n] - c1[s]) / n; var = np.maximum((c2[s + n] - c2[s]) / n - mu ** 2, 1e-20)
    return mu + m0, 0.5 * np.log(var)

class Ref:
    """SNR-aware reference on one statistic: ref_c(s) = a_c + b*s (shared b), LedoitWolf residual covariance"""
    def __init__(self, ks, n, kind, cols):
        self.n, self.kind, self.cols = n, kind, cols
        G = [(self.stat(k, max(1, n // 8)), k) for k in ks]; G = [(g, k) for g, k in G if len(g) and np.isfinite(SNR(k))]
        self.sc = StandardScaler().fit(np.concatenate([g for g, _ in G]))
        Zr = [(self.sc.transform(g), S2I[k[0]], SNR(k)) for g, k in G]; cls = sorted({c for _, c, _ in Zr})
        per = {c: (np.stack([z.mean(0) for z, cc, _ in Zr if cc == c]), np.array([s for _, cc, s in Zr if cc == c])) for c in cls}
        num = sum(((s - s.mean())[:, None] * (M - M.mean(0))).sum(0) for M, s in per.values()); den = sum(((s - s.mean()) ** 2).sum() for _, s in per.values())
        self.b = num / max(den, 1e-12); self.a = {c: M.mean(0) - self.b * s.mean() for c, (M, s) in per.items()}
        R = np.concatenate([z - (self.a[c] + self.b * s) for z, c, s in Zr]); self.P = np.linalg.pinv(LedoitWolf().fit(R).covariance_)
    def stat(self, k, stride=None):
        mu, ls = win_stats(k, self.n, stride); X = mu if self.kind == "mean" else ls
        return X[:, self.cols]
    def add(self, h, ks):
        G = [(self.stat(k, max(1, self.n // 8)), k) for k in ks]; G = [(g, k) for g, k in G if len(g) and np.isfinite(SNR(k))]
        if not G: return False
        zm = np.stack([self.sc.transform(g).mean(0) for g, _ in G]); s = np.array([SNR(k) for _, k in G])
        self.a[S2I[h]] = zm.mean(0) - self.b * s.mean(); return True
    def d2(self, X, s, c):
        df = self.sc.transform(X) - (self.a[c] + self.b * s); return np.einsum("ni,ij,nj->n", df, self.P, df)

def avg_fp(m, n, ks):
    G = [(feats(k, repS, n, max(1, n // 8)), k) for k in ks]; G = [(g, k) for g, k in G if len(g) and np.isfinite(SNR(k))]
    if not G: return None
    zm = np.stack([(m.sc.transform(g) @ m.Pp).mean(0) for g, _ in G]); s = np.array([SNR(k) for _, k in G])
    return zm.mean(0) - m.b * s.mean()

def raw_mean(h, gal):
    A = [FF[k][fs_].astype(np.float64) for k in keys(gal) if k[0] == h and len(FF[k][fs_])]
    A = [a if sl_ is None else a[:, sl_] for a in A]
    return np.mean([a.mean(0) for a in A], 0) if A else None

def decide14(m, H, J, mu, ls, s, t, tau, r, rh, rj):
    """D0..D3 decisions for windows (averages mu, log-stds ls) claiming radio t"""
    Z = m.sc.transform(mu) @ m.Pp; M = np.stack([m.a[c] + m.b * s for c in m.cls]); df = Z[:, None] - M[None]
    d2 = np.einsum("nci,ij,ncj->nc", df, m.P, df); L = -0.5 * d2; L -= L.max(1, keepdims=True); p = np.exp(L); p /= p.sum(1, keepdims=True)
    j = m.cls.index(t); D0 = (p[:, j] >= tau) & (d2[:, j] <= r)
    ok_h = H.d2(mu[:, COL_HARD], s, t) <= rh; ok_j = J.d2(ls, s, t) <= rj
    return {"D0 final system (gate)": D0, "D1 + hard-trait check": D0 & ok_h, "D2 + jitter check": D0 & ok_j, "D3 + both checks": D0 & ok_h & ok_j}

R14, ERRS14 = [], []
for sname, (gal, val, tst) in SPLITS14.items():
    for n_ in PACKETS14:
        for new, strangers in tqdm(FOLDS14, desc=f"{sname[:5]} | {n_}"):
            try:
                known_keys = [k for k in keys(gal) if k[0] not in set(new) | set(strangers)]
                base = M10(known_keys, n_, True); H = Ref(known_keys, n_, "mean", COL_HARD); J = Ref(known_keys, n_, "spread", COL_ALL)
                yv, Sv, Dv = base.run(val); kv = np.isin(yv, base.cls); yv, Sv, Dv = yv[kv], Sv[kv], Dv[kv]; iv = np.arange(len(yv))
                mkv = np.zeros_like(Sv, bool); mkv[:, base.cls] = True; mkv[iv, yv] = False
                tau = thr_for_far(Sv[mkv], 0.001); tau = tau if tau > 0 else np.nextafter(0, 1); r = np.quantile(Dv[iv, yv], 0.99)
                dh, dj = [], []                                                    # extra-check radii: 99 % of genuine val windows
                for k in keys(val):
                    c = S2I[k[0]]
                    if c not in base.cls: continue
                    mu, ls = win_stats(k, n_); s = SNR(k)
                    if len(mu) and np.isfinite(s): dh.append(H.d2(mu[:, COL_HARD], s, c)); dj.append(J.d2(ls, s, c))
                rh, rj = np.quantile(np.concatenate(dh), 0.99), np.quantile(np.concatenate(dj), 0.99)
                m = copy.deepcopy(base); one = lambda h: [k for k in keys([26], (1,)) if k[0] == h]
                for h in new:
                    a_ = avg_fp(m, n_, one(h))
                    if a_ is not None and H.add(h, one(h)) and J.add(h, one(h)): m.a[S2I[h]] = a_; m.cls = sorted(set(m.cls) | {S2I[h]})
                reg = list(m.cls); MU = {c: raw_mean(SER[c], gal) for c in reg}
                datas = [("development", None)] + ([("UNTOUCHED", tst)] if HAS_UNTOUCHED else [])
                for dname, ud in datas:
                    def windows(h):
                        W = []
                        for k in [k for k in keys(tst) if k[0] == h]:
                            mu, ls = win_stats(k, n_); s = SNR(k)
                            if len(mu) and np.isfinite(s): W.append((mu, ls, s))
                        return W
                    if ud is None: WIN = {SER[c]: windows(SER[c]) for c in reg} | {h: windows(h) for h in strangers}
                    else:
                        with untouched(ud): WIN = {SER[c]: windows(SER[c]) for c in reg} | {h: windows(h) for h in strangers}
                    for c in reg:                                                  # cost: real radios claiming themselves
                        if not WIN[SER[c]]: continue
                        res = [decide14(m, H, J, mu, ls, s, c, tau, r, rh, rj) for mu, ls, s in WIN[SER[c]]]
                        for dn in res[0]:
                            R14.append(dict(data=dname, split=sname, packets=n_, defense=dn, kind="genuine",
                                            group="new" if SER[c] in new else "known", level="", closest=False, accepted=np.concatenate([x[dn] for x in res]).mean() * 100))
                    for h in strangers:                                            # benefit: spoofing strangers
                        mu_h = raw_mean(h, gal); a_h = avg_fp(m, n_, [k for k in keys(gal) if k[0] == h])
                        if mu_h is None or a_h is None or not WIN[h]: continue
                        closest = min(reg, key=lambda c: float((a_h - m.a[c]) @ m.P @ (a_h - m.a[c])))   # labelling only
                        for lname, cols, alpha in LEVELS:
                            for t in reg:
                                if MU[t] is None: continue
                                delta = np.zeros(len(NAMES)); delta[cols] = alpha * (MU[t] - mu_h)[cols]
                                res = [decide14(m, H, J, mu + delta, ls, s, t, tau, r, rh, rj) for mu, ls, s in WIN[h]]
                                for dn in res[0]:
                                    R14.append(dict(data=dname, split=sname, packets=n_, defense=dn, kind="spoof", group="",
                                                    level=lname, closest=(t == closest), accepted=np.concatenate([x[dn] for x in res]).mean() * 100))
            except Exception as e:
                ERRS14.append((sname, n_, tuple(new), repr(e))); traceback.print_exc(limit=1)
E14 = pd.DataFrame(R14); E14.to_csv(os.path.join(WORK, "E14_antispoofing.csv"))
print(f"E14 finished: {len(E14)} rows saved, {len(ERRS14)} folds failed", ERRS14[:3])
order = [l for l, _, _ in LEVELS]; DEF = list(dict.fromkeys(E14.defense))
for dname in (["UNTOUCHED"] if HAS_UNTOUCHED else []) + ["development"]:
    d = E14[E14.data == dname]
    for sname in SPLITS14:
        for n_ in PACKETS14:
            x = d[(d.split == sname) & (d.packets == n_)]
            g = x[x.kind == "genuine"].pivot_table(index="defense", columns="group", values="accepted", aggfunc="mean").reindex(DEF)
            g.columns = [f"GAR_{c}" for c in g.columns]
            sp = x[x.kind == "spoof"]
            a = sp.pivot_table(index="defense", columns="level", values="accepted", aggfunc="mean").reindex(DEF)[order]
            cl = sp[sp.closest].pivot_table(index="defense", columns="level", values="accepted", aggfunc="mean").reindex(DEF)[order]
            print(f"\n=== E14 [{dname} | {sname} | {n_} packets] real radios accepted (GAR, %) | spoofing STRANGER accepted, average target (%) ===")
            print(pd.concat([g, a], axis=1).round(2).to_string())
            print(f"--- same, spoofing stranger claiming its CLOSEST registered radio (%) ---")
            print(cl.round(2).to_string())
