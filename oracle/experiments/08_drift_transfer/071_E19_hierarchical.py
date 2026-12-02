"""E19. HIERARCHICAL POPULATION-TO-DEVICE AUTHENTICATION (combines the three parts that worked)

Stage E19 of the ORACLE authentication pipeline (stage 71 of 82 in run order).
Source: notebook cell(s) 101. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== E19. HIERARCHICAL POPULATION-TO-DEVICE AUTHENTICATION (combines the three parts that worked) =====================
# Idea: every radio's model = what the POPULATION of known radios teaches + what THIS radio's own (small) data shows.
#   level 1  population drift transfer (E9/E18): x~ = (I - V V^T) x,  mu_c(s) = a_c + b*s      (V, b learned from known radios)
#   level 2  identity-specific spread (F1):     Sigma_c* = 1/2 Sigma_c_own + 1/2 Sigma_pool        (own spread, shrunk to the population)
#            score: log p(x|c) = -1/2 (x~ - mu_c)^T Sigma_c*^-1 (x~ - mu_c) - 1/2 log|Sigma_c*|  -> posterior over registered radios
#   level 3  risk-aware evidence (E17): radios whose nearest registered neighbour is closest (riskiest third) are decided on
#            512 packets, the others on 256; risk computed from registered radios' stored averages only (strangers never used)
# Same full open set as E12: 10 KNOWN radios train; 4 NEW radios enrolled from ONE recording (26 ft, run 1); 2 STRANGERS never trained
# or registered. New radios get their own spread from that one recording. All thresholds from VALIDATION data of the known radios only.
# Variants:  H0 plain LDA | H1 population drift transfer (V + b) | H2 H1 + identity-specific spread | H3 H2 + risk-aware evidence
# Controls:  K2 H1 + the spread of a RANDOM other radio (is the radio's OWN spread what helps?)
#            K3 H2 + 512 packets for RANDOM identities (same count, 10 draws) (is the risk ranking what helps?)
# Shrinkage 1/2 and "riskiest third" are fixed in advance (same as F1 and E17). Compared at the usual operating point and at the SAME GAR.
assert "M10" in globals(), "run E10 (v2) first (defines M10)"
import copy, traceback
from collections import defaultdict
from tqdm import tqdm
SNR = lambda k: float(INFO[k]["snr_db"])
HAS_UNTOUCHED = "untouched" in globals() and "FF_B" in globals()
SPLITS19 = {"paper split": ([2, 14, 26, 50, 62], [38], [8, 20, 32, 44, 56]), "confirmation split": ([8, 26, 44, 62], [32], [14, 20, 38, 50, 56])}
FARS19 = np.array([0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10]); GQ19 = np.array([0.999, 0.99, 0.97, 0.95, 0.90, 0.85, 0.80, 0.70])
FOLDS19 = []
for sd in range(5):
    perm = list(np.array(SER)[np.random.default_rng(100 + sd).permutation(len(SER))])          # same partitions as E12-E18
    for j in range(0, len(SER), 4):
        FOLDS19.append((perm[j:j + 4], [perm[(j + 4 + t) % len(SER)] for t in range(2)]))

def zwin(m, k, stride=None):
    Q = feats(k, repS, m.n, stride); return (m.sc.transform(Q) @ m.Pp, SNR(k)) if len(Q) and np.isfinite(SNR(k)) else (None, None)

def enroll_mean(m, h):
    G = [zwin(m, k, max(1, m.n // 8)) for k in keys([26], (1,)) if k[0] == h]; G = [(z, s) for z, s in G if z is not None]
    if not G: return False
    m.a[S2I[h]] = np.stack([z.mean(0) for z, _ in G]).mean(0) - m.b * np.mean([s for _, s in G]); m.cls = sorted(set(m.cls) | {S2I[h]}); return True

class Hier:
    """frozen population model (M10 with V + b) + per-radio spread; scoring = Gaussian posterior over registered radios"""
    def __init__(self, known_keys, new, n, plain=False):
        self.m = M10(known_keys, n, not plain); self.plain = plain; m = self.m
        self.Spool = np.linalg.pinv(m.P); self.own = {}
        for c in list(m.cls):
            R = [z - (m.a[c] + m.b * s) for z, s in (zwin(m, k, max(1, n // 8)) for k in known_keys if S2I[k[0]] == c) if z is not None]
            self.own[c] = np.cov(np.concatenate(R), rowvar=False)
        for h in new:
            if enroll_mean(m, h):
                c = S2I[h]; R = [z - (m.a[c] + m.b * s) for z, s in (zwin(m, k, max(1, n // 8)) for k in keys([26], (1,)) if k[0] == h) if z is not None]
                self.own[c] = np.cov(np.concatenate(R), rowvar=False) if sum(len(r) for r in R) > 2 else self.Spool.copy()
        self.set_spread("pooled")
    def set_spread(self, mode, seed=0):
        m, cls = self.m, self.m.cls; self.Pi, self.ld = {}, {}
        perm = {c: c for c in cls}
        if mode == "random":
            rng = np.random.default_rng(seed)
            while True:
                p = rng.permutation(cls)
                if all(a != b for a, b in zip(cls, p)): break
            perm = dict(zip(cls, p))
        for c in cls:
            S = self.Spool if mode == "pooled" else 0.5 * self.own[perm[c]] + 0.5 * self.Spool
            self.Pi[c] = np.linalg.pinv(S); self.ld[c] = np.linalg.slogdet(S)[1] if mode != "pooled" else 0.0
    def run(self, ds):
        m = self.m; Y, S, D = [], [], []
        for k in keys(ds):
            z, s = zwin(m, k)
            if z is None: continue
            d2 = np.stack([np.einsum("ni,ij,nj->n", z - (m.a[c] + m.b * s), self.Pi[c], z - (m.a[c] + m.b * s)) for c in m.cls], 1)
            L = -0.5 * d2 - 0.5 * np.array([self.ld[c] for c in m.cls])[None]; L -= L.max(1, keepdims=True); p = np.exp(L); p /= p.sum(1, keepdims=True)
            ss = np.zeros((len(z), len(SER))); ss[:, m.cls] = p; dd = np.full((len(z), len(SER)), np.inf); dd[:, m.cls] = d2
            S.append(ss); D.append(dd); Y.append(np.full(len(z), S2I[k[0]]))
        return np.concatenate(Y), np.concatenate(S), np.concatenate(D)

def calibrate(sysm, val, known):
    yv, Sv, Dv = sysm.run(val); kv = np.isin(yv, known); yv, Sv, Dv = yv[kv], Sv[kv], Dv[kv]; iv = np.arange(len(yv))
    mkv = np.zeros_like(Sv, bool); mkv[:, known] = True; mkv[iv, yv] = False
    return np.array([max(thr_for_far(Sv[mkv], f), np.nextafter(0, 1)) for f in FARS19]), np.quantile(Dv[iv, yv], GQ19)

def acc_table(sysm, TH, RAD, tst, ud):
    if ud is None: yt, St, Dt = sysm.run(tst)
    else:
        with untouched(ud): yt, St, Dt = sysm.run(tst)
    out = {}
    for r in np.unique(yt):
        w = yt == r
        out[r] = {t: ((St[w, t][:, None, None] >= TH[None, :, None]) & (Dt[w, t][:, None, None] <= RAD[None, None, :])).mean(0) for t in sysm.m.cls}
    return out

ACC19, PK19, ERRS19 = defaultdict(list), defaultdict(list), []
for sname, (gal, val, tst) in SPLITS19.items():
    for new, strangers in tqdm(FOLDS19, desc=sname):
        try:
            known_keys = [k for k in keys(gal) if k[0] not in set(new) | set(strangers)]
            H = {n: Hier(known_keys, new, n) for n in [256, 512]}; P0 = {n: Hier(known_keys, new, n, plain=True) for n in [256, 512]}
            ref = H[512].m; reg = list(ref.cls); known = [c for c in reg if SER[c] not in new]; ni = [c for c in reg if SER[c] in new]
            si = [S2I[h] for h in strangers]; Pp_ = np.linalg.pinv(H[512].Spool)
            dist = lambda u, v: float((ref.a[u] - ref.a[v]) @ Pp_ @ (ref.a[u] - ref.a[v]))
            look_new = {t: min((o for o in reg if o != t), key=lambda o: dist(t, o)) for t in ni}       # labelling only
            close_str = {}
            for h in strangers:
                G = [zwin(ref, k, max(1, 64)) for k in keys(gal) if k[0] == h]; G = [(z, s) for z, s in G if z is not None]
                if G:
                    ah = np.stack([z.mean(0) for z, _ in G]).mean(0) - ref.b * np.mean([s for _, s in G])
                    close_str[S2I[h]] = min(reg, key=lambda c: float((ah - ref.a[c]) @ Pp_ @ (ah - ref.a[c])))
            risk = {c: min(dist(c, o) for o in reg if o != c) for c in reg}; nhi = int(np.ceil(len(reg) / 3))
            hi_risk = set(sorted(reg, key=risk.get)[:nhi]); rng = np.random.default_rng(len(ACC19))
            datas = [("development", None)] + ([("UNTOUCHED", tst)] if HAS_UNTOUCHED else [])
            for dname, ud in datas:
                T = {}
                for n in [256, 512]:
                    for nm, sysm, mode in [("H0", P0[n], "pooled"), ("H1", H[n], "pooled"), ("H2", H[n], "own"), ("K2", H[n], "random")]:
                        sysm.set_spread(mode); TH, RAD = calibrate(sysm, val, known); T[(nm, n)] = acc_table(sysm, TH, RAD, tst, ud)
                    H[n].set_spread("pooled")
                POL = {f"H0 plain LDA | {n}": (("H0", n), set()) for n in [256, 512]}
                POL.update({f"H1 drift transfer | {n}": (("H1", n), set()) for n in [256, 512]})
                POL.update({f"H2 + identity spread | {n}": (("H2", n), set()) for n in [256, 512]})
                POL.update({f"K2 control: random spread | {n}": (("K2", n), set()) for n in [256, 512]})
                POL["H3 + risk-aware evidence (256/512)"] = ("H2", hi_risk)
                for i in range(10): POL[f"K3 control: random evidence (256/512) #{i}"] = ("H2", set(rng.choice(reg, nhi, replace=False)))
                for pname, (spec, hi) in POL.items():
                    if isinstance(spec, tuple): A = lambda r, t: T[spec].get(r, {}).get(t); pk = spec[1]
                    else: A = lambda r, t, s_=spec, h_=hi: T[(s_, 512 if t in h_ else 256)].get(r, {}).get(t); pk = np.mean([512 if c in hi else 256 for c in reg])
                    def add(what, pairs):
                        v = [A(r, t) for r, t in pairs]; v = [x for x in v if x is not None]
                        if v: ACC19[(dname, sname, pname, what)].append(np.mean(v, 0))
                    add("GAR NEW radios", [(c, c) for c in ni]); add("GAR known radios", [(c, c) for c in known])
                    add("stranger -> any radio", [(h, t) for h in si for t in reg]); add("stranger -> closest radio", list(close_str.items()))
                    add("known -> new radio", [(r, t) for r in known for t in ni]); add("new -> new radio", [(r, t) for r in ni for t in ni if r != t])
                    add("look-alike -> new radio", [(look_new[t], t) for t in ni])
                    PK19[(dname, sname, pname)].append(pk)
        except Exception as e:
            ERRS19.append((sname, tuple(new), repr(e))); traceback.print_exc(limit=1)
rows = []
for (dname, sname, pname, what), L in ACC19.items():
    M_ = np.mean(L, 0) * 100; grp = pname.split(" #")[0]
    for i, f in enumerate(FARS19):
        for j, q in enumerate(GQ19): rows.append(dict(data=dname, split=sname, policy=grp, what=what, far=f, gate=q, accepted=M_[i, j],
                                                     mean_packets=np.mean(PK19[(dname, sname, pname)])))
E19 = pd.DataFrame(rows).groupby(["data", "split", "policy", "what", "far", "gate"], sort=False).mean().reset_index()
E19.to_csv(os.path.join(WORK, "E19_hierarchical.csv"))
print(f"E19 finished: {len(E19)} rows saved, {len(ERRS19)} folds failed", ERRS19[:3])

WHAT = ["GAR NEW radios", "GAR known radios", "stranger -> any radio", "stranger -> closest radio", "known -> new radio", "new -> new radio", "look-alike -> new radio"]
ORDER = list(dict.fromkeys(E19.policy))
for dname in (["UNTOUCHED"] if HAS_UNTOUCHED else []) + ["development"]:
    d = E19[(E19.data == dname) & (E19.far == 0.001) & (E19.gate == 0.99)]
    Tb = d.pivot_table(index=["split", "policy"], columns="what", values="accepted", sort=False)[WHAT]
    Tb["mean_packets"] = d.groupby(["split", "policy"], sort=False).mean_packets.mean()
    print(f"\n=== E19 [{dname}] (a) USUAL OPERATING POINT (0.1 % val FAR, gate 99 %) — new radios from ONE recording (%) ===")
    print(Tb.reindex([(s, p) for s in SPLITS19 for p in ORDER]).round(2).to_string())
def frontier19(d, p, what, x):
    g = d[(d.policy == p) & (d.what == "GAR NEW radios")].set_index(["far", "gate"]).accepted
    a = d[(d.policy == p) & (d.what == what)].set_index(["far", "gate"]).accepted
    idx = g.index.intersection(a.index); g, a = g[idx].values, a[idx].values
    return a[g >= x].min() if (g >= x).any() else np.nan
DATA = "UNTOUCHED" if HAS_UNTOUCHED else "development"
for sname in SPLITS19:
    d = E19[(E19.data == DATA) & (E19.split == sname)]; out = {}
    for x in [85, 80, 75]:
        for p in ORDER: out[(f"NEW-radio GAR >= {x} %", p)] = {w: frontier19(d, p, w, x) for w in WHAT[2:]}
    print(f"\n=== E19 [{DATA} | {sname}] (b) SAME GAR for NEW radios: lowest attack acceptance (%) (nan = GAR not reachable) ===")
    print(pd.DataFrame(out).T.round(2).to_string())
print("\nThe hierarchy is supported if each level adds something (H0 -> H1 -> H2 -> H3) and each control (K2, K3) does worse than the level it mimics.")
