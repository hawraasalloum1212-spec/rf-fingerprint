"""E18. ABLATION OF THE PROPOSED METHOD: "POPULATION DRIFT TRANSFER" FOR ONE-RECORDING ENROLLMENT

Stage E18 of the ORACLE authentication pipeline (stage 70 of 82 in run order).
Source: notebook cell(s) 100. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== E18. ABLATION OF THE PROPOSED METHOD: "POPULATION DRIFT TRANSFER" FOR ONE-RECORDING ENROLLMENT =====================
# Claim to prove: how fingerprints move with distance is SHARED across radios, so it can be learned from a population of known radios
# and TRANSFERRED to a brand-new radio that gives only ONE recording:
#     x~ = (I - V V^T) x          V = top-3 drift directions learned from the KNOWN radios (recording mean - radio mean)
#     mu_c(s) = a_c + b * s       b = SNR slope shared by the population; a_c from the new radio's single recording
# Same full open set as E12: 10 KNOWN radios train; 4 NEW radios enrolled from ONE recording (26 ft, run 1); 2 STRANGERS never trained
# or registered. Tested at never-enrolled distances, development + UNTOUCHED data. Variants (only the model changes):
#   P0  plain LDA (paper baseline)                     | P1  same estimator, no transfer (neither V nor b)
#   P2  + drift removal only (V)                       | P3  + SNR reference only (b)
#   P4  PROPOSED: V + b ("both together")
#   K1  CONTROL: 3 RANDOM directions instead of V (+ b) -> are the learned directions what helps?
#   K2  CONTROL: V + b fitted with SHUFFLED SNR labels  -> is the population's real SNR link what helps?
# Reported (a) at the usual operating point (0.1 % val FAR, gate 99 %) and (b) at the SAME GAR (ROC-style frontier, as in E16).
assert "M10" in globals(), "run E10 (v2) first (defines M10)"
import copy, traceback
from collections import defaultdict
from tqdm import tqdm
from sklearn.covariance import LedoitWolf
SNR = lambda k: float(INFO[k]["snr_db"])
HAS_UNTOUCHED = "untouched" in globals() and "FF_B" in globals()
SPLITS18 = {"paper split": ([2, 14, 26, 50, 62], [38], [8, 20, 32, 44, 56]), "confirmation split": ([8, 26, 44, 62], [32], [14, 20, 38, 50, 56])}
PACKETS18 = [256, 512]
FARS18 = np.array([0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10]); GQ18 = np.array([0.999, 0.99, 0.97, 0.95, 0.90, 0.85, 0.80, 0.70])
OP = (list(FARS18).index(0.001), list(GQ18).index(0.99))                      # the usual operating point
FOLDS18 = []
for sd in range(5):
    perm = list(np.array(SER)[np.random.default_rng(100 + sd).permutation(len(SER))])          # same partitions as E12-E17
    for j in range(0, len(SER), 4):
        FOLDS18.append((perm[j:j + 4], [perm[(j + 4 + t) % len(SER)] for t in range(2)]))

class M18:
    """population model with switchable drift directions (V) and SNR reference (b); same scoring as M10"""
    run = M10.run
    def __init__(self, ks, n, V_mode, b_mode, seed=0):
        self.n = n; rng = np.random.default_rng(seed)
        G = [(feats(k, repS, n, max(1, n // 8)), k) for k in ks]; G = [(g, k) for g, k in G if len(g) and np.isfinite(SNR(k))]
        X = np.concatenate([g for g, _ in G]); self.sc = StandardScaler().fit(X); d = X.shape[1]
        Zr = [(self.sc.transform(g), S2I[k[0]], SNR(k)) for g, k in G]; self.Pp = np.eye(d)
        if V_mode == "real":                                                 # drift directions of the KNOWN radios
            rm = np.stack([z.mean(0) for z, _, _ in Zr]); lab = np.array([c for _, c, _ in Zr])
            dev = np.stack([rm[i] - rm[lab == lab[i]].mean(0) for i in range(len(rm))])
            V = np.linalg.svd(dev - dev.mean(0), full_matrices=False)[2][:3].T; self.Pp = np.eye(d) - V @ V.T
        elif V_mode == "random":
            V = np.linalg.qr(rng.standard_normal((d, 3)))[0]; self.Pp = np.eye(d) - V @ V.T
        if b_mode == "shuffled":
            sv = np.array([s for _, _, s in Zr]); sv = rng.permutation(sv); Zr = [(z, c, s) for (z, c, _), s in zip(Zr, sv)]
        Zr = [(z @ self.Pp, c, s) for z, c, s in Zr]; self.cls = sorted({c for _, c, _ in Zr})
        per = {c: (np.stack([z.mean(0) for z, cc, _ in Zr if cc == c]), np.array([s for _, cc, s in Zr if cc == c])) for c in self.cls}
        if b_mode in ("real", "shuffled"):
            num = sum(((s - s.mean())[:, None] * (M - M.mean(0))).sum(0) for M, s in per.values()); den = sum(((s - s.mean()) ** 2).sum() for _, s in per.values())
            self.b = num / max(den, 1e-12)
        else: self.b = np.zeros(d)
        self.a = {c: M.mean(0) - self.b * s.mean() for c, (M, s) in per.items()}
        R = np.concatenate([z - (self.a[c] + self.b * s) for z, c, s in Zr]); self.P = np.linalg.pinv(LedoitWolf().fit(R).covariance_)

VARIANTS18 = {"P0 plain LDA (paper baseline)": lambda ks, n: M10(ks, n, False),
              "P1 no transfer (same estimator)": lambda ks, n: M18(ks, n, "none", "none"),
              "P2 drift removal only (V)": lambda ks, n: M18(ks, n, "real", "none"),
              "P3 SNR reference only (b)": lambda ks, n: M18(ks, n, "none", "real"),
              "P4 PROPOSED: V + b": lambda ks, n: M10(ks, n, True),
              "K1 control: random directions + b": lambda ks, n: M18(ks, n, "random", "real"),
              "K2 control: V + b on shuffled SNR": lambda ks, n: M18(ks, n, "real", "shuffled")}

def enroll(m, h, n):
    ks = [k for k in keys([26], (1,)) if k[0] == h and np.isfinite(SNR(k))]
    G = [(feats(k, repS, n, max(1, n // 8)), k) for k in ks]; G = [(g, k) for g, k in G if len(g)]
    if not G: return False
    zm = np.stack([(m.sc.transform(g) @ m.Pp).mean(0) for g, _ in G]); s = np.array([SNR(k) for _, k in G])
    m.a[S2I[h]] = zm.mean(0) - m.b * s.mean(); m.cls = sorted(set(m.cls) | {S2I[h]}); return True

ACC18, ERRS18 = defaultdict(list), []
for sname, (gal, val, tst) in SPLITS18.items():
    for n_ in PACKETS18:
        for new, strangers in tqdm(FOLDS18, desc=f"{sname[:5]} | {n_}"):
            try:
                known_keys = [k for k in keys(gal) if k[0] not in set(new) | set(strangers)]
                # attack labels from the PROPOSED model only (identical for every variant; never used by any system)
                ref = M10(known_keys, n_, True); [enroll(ref, h, n_) for h in new]; reg = list(ref.cls)
                dist = lambda u, v: float((ref.a[u] - ref.a[v]) @ ref.P @ (ref.a[u] - ref.a[v]))
                look_new = {S2I[h]: min((o for o in reg if o != S2I[h]), key=lambda o: dist(S2I[h], o)) for h in new if S2I[h] in reg}
                close_str = {}
                for h in strangers:
                    ks = [k for k in keys(gal) if k[0] == h and np.isfinite(SNR(k))]
                    G = [(feats(k, repS, n_, max(1, n_ // 8)), k) for k in ks]; G = [(g, k) for g, k in G if len(g)]
                    if G:
                        ah = np.stack([(ref.sc.transform(g) @ ref.Pp).mean(0) for g, _ in G]).mean(0) - ref.b * np.mean([SNR(k) for _, k in G])
                        close_str[S2I[h]] = min(reg, key=lambda c: float((ah - ref.a[c]) @ ref.P @ (ah - ref.a[c])))
                ni = [S2I[h] for h in new if S2I[h] in reg]; si = [S2I[h] for h in strangers]; ki = [c for c in reg if c not in ni]
                for vname, make in VARIANTS18.items():
                    m = make(known_keys, n_)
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
                            if v: ACC18[(dname, sname, n_, vname, what)].append(np.mean(v, 0))
                        add("GAR known radios", [(c, c) for c in ki]); add("GAR NEW radios", [(c, c) for c in ni])
                        add("stranger -> any radio", [(h, t) for h in si for t in reg]); add("stranger -> closest radio", list(close_str.items()))
                        add("known -> new radio", [(r, t) for r in ki for t in ni]); add("new -> new radio", [(r, t) for r in ni for t in ni if r != t])
                        add("look-alike -> new radio", [(look_new[t], t) for t in ni if t in look_new])
            except Exception as e:
                ERRS18.append((sname, n_, tuple(new), repr(e))); traceback.print_exc(limit=1)
rows = []
for (dname, sname, n_, vname, what), L in ACC18.items():
    M_ = np.mean(L, 0) * 100
    for i, f in enumerate(FARS18):
        for j, q in enumerate(GQ18): rows.append(dict(data=dname, split=sname, packets=n_, variant=vname, what=what, far=f, gate=q, accepted=M_[i, j]))
E18 = pd.DataFrame(rows); E18.to_csv(os.path.join(WORK, "E18_drift_transfer_ablation.csv"))
print(f"E18 finished: {len(E18)} rows saved, {len(ERRS18)} folds failed", ERRS18[:3])

WHAT = ["GAR NEW radios", "GAR known radios", "stranger -> any radio", "stranger -> closest radio", "known -> new radio", "new -> new radio", "look-alike -> new radio"]
VN = list(VARIANTS18)
for dname in (["UNTOUCHED"] if HAS_UNTOUCHED else []) + ["development"]:
    d = E18[(E18.data == dname) & (E18.far == 0.001) & (E18.gate == 0.99)]
    T = d.pivot_table(index=["split", "packets", "variant"], columns="what", values="accepted", sort=False)[WHAT]
    print(f"\n=== E18 [{dname}] (a) USUAL OPERATING POINT (0.1 % val FAR, gate 99 %) — new radios enrolled from ONE recording (%) ===")
    print(T.reindex([(s, p, v) for s in SPLITS18 for p in PACKETS18 for v in VN]).round(2).to_string())
def frontier(d, v, what, x):
    g = d[(d.variant == v) & (d.what == "GAR NEW radios")].set_index(["far", "gate"]).accepted
    a = d[(d.variant == v) & (d.what == what)].set_index(["far", "gate"]).accepted
    idx = g.index.intersection(a.index); g, a = g[idx].values, a[idx].values
    return a[g >= x].min() if (g >= x).any() else np.nan
DATA = "UNTOUCHED" if HAS_UNTOUCHED else "development"
for sname in SPLITS18:
    for n_ in PACKETS18:
        d = E18[(E18.data == DATA) & (E18.split == sname) & (E18.packets == n_)]; out = {}
        for x in [85, 80, 75]:
            for v in VN: out[(f"NEW-radio GAR >= {x} %", v)] = {w: frontier(d, v, w, x) for w in WHAT[2:]}
        print(f"\n=== E18 [{DATA} | {sname} | {n_} packets] (b) SAME GAR for NEW radios: lowest attack acceptance (%) (nan = GAR not reachable) ===")
        print(pd.DataFrame(out).T.round(2).to_string())
print("\nThe method is supported if P4 beats P0/P1, if BOTH parts (P2, P3) contribute, and if the controls K1/K2 do NOT reach P4.")
