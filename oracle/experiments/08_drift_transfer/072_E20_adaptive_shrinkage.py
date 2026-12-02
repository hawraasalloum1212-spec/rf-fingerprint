"""E20. DATA-ADAPTIVE SHRINKAGE: each radio trusts its OWN spread in proportion to how much data it has

Stage E20 of the ORACLE authentication pipeline (stage 72 of 82 in run order).
Source: notebook cell(s) 102. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== E20. DATA-ADAPTIVE SHRINKAGE: each radio trusts its OWN spread in proportion to how much data it has =====================
# Completes the population-to-device model of E19. Level 2 becomes
#     Sigma_c* = lam_c * Sigma_own + (1 - lam_c) * Sigma_pool,     lam_c = n_c / (n_c + kappa)
# n_c = number of enrollment windows of radio c (known radios: many; a NEW radio from ONE recording: few) -> new radios lean on the
# population, and move toward their own spread as they collect data (empirical-Bayes shrinkage).
# kappa is chosen on VALIDATION only, with no attacker data: every KNOWN radio pretends to be new (mean + spread from its single 26 ft,
# run 1 recording), and kappa maximises the likelihood of that radio's OWN validation-distance windows (a held-out distance).
# Same full open set as E12/E19 (10 known train; 4 new from ONE recording; 2 strangers never trained or registered).
# Variants:  H1 drift transfer (pooled spread) | H2 fixed 1/2 (E19) | H2a ADAPTIVE lam_c (kappa from validation)  <- proposed level 2
#            H3a H2a + risk-aware evidence (riskiest third on 512 packets, rest 256)                             <- full proposed method
# Controls:  K4 H2a form but lam_c drawn at RANDOM per radio (is the data-driven weighting what helps?)
#            K3 H2a + 512 packets for RANDOM identities (same count, 10 draws)
assert all(v in globals() for v in ["Hier", "zwin", "calibrate", "acc_table", "frontier19", "FARS19", "GQ19"]), "run E19 first (it defines the helpers used here)"
import copy, traceback
from collections import defaultdict
from tqdm import tqdm
SNR = lambda k: float(INFO[k]["snr_db"])
HAS_UNTOUCHED = "untouched" in globals() and "FF_B" in globals()
SPLITS20 = {"paper split": ([2, 14, 26, 50, 62], [38], [8, 20, 32, 44, 56]), "confirmation split": ([8, 26, 44, 62], [32], [14, 20, 38, 50, 56])}
KAPPAS = np.array([3, 10, 30, 100, 300, 1000, 3000, 10000, 1e9])            # 1e9 ~ "use the population spread only"
FARS20, GQ20 = FARS19, GQ19
FOLDS20 = []
for sd in range(5):
    perm = list(np.array(SER)[np.random.default_rng(100 + sd).permutation(len(SER))])          # same partitions as E12-E19
    for j in range(0, len(SER), 4):
        FOLDS20.append((perm[j:j + 4], [perm[(j + 4 + t) % len(SER)] for t in range(2)]))

def resid(m, c, ks, stride):
    R = [z - (m.a[c] + m.b * s) for z, s in (zwin(m, k, stride) for k in ks) if z is not None]
    return np.concatenate(R) if R else np.zeros((0, len(m.Pp)))

class Hier20(Hier):
    """Hier (E19) + window counts n_c and data-adaptive shrinkage"""
    def __init__(self, known_keys, new, n):
        super().__init__(known_keys, new, n); m = self.m; st = max(1, n // 8); self.nwin = {}
        for c in m.cls:
            ks = [k for k in known_keys if S2I[k[0]] == c] if SER[c] not in new else [k for k in keys([26], (1,)) if k[0] == SER[c]]
            self.nwin[c] = len(resid(m, c, ks, st))
    def set_lambda(self, lam):
        m = self.m; self.Pi, self.ld = {}, {}
        for c in m.cls:
            S = lam[c] * self.own[c] + (1 - lam[c]) * self.Spool; self.Pi[c] = np.linalg.pinv(S); self.ld[c] = np.linalg.slogdet(S)[1]

def choose_kappa(h, known, known_keys, val):
    """validation-only empirical Bayes: known radios enrolled from ONE recording; maximise likelihood of their own val windows"""
    m = h.m; st = max(1, m.n // 8); ll = np.zeros(len(KAPPAS))
    for c in known:
        G = [zwin(m, k, st) for k in keys([26], (1,)) if k[0] == SER[c]]; G = [(z, s) for z, s in G if z is not None]
        if not G: continue
        a1 = np.stack([z.mean(0) for z, _ in G]).mean(0) - m.b * np.mean([s for _, s in G])
        R1 = np.concatenate([z - (a1 + m.b * s) for z, s in G]); n1 = len(R1); S1 = np.cov(R1, rowvar=False)
        V = [zwin(m, k) for k in keys(val) if k[0] == SER[c]]; V = [(z, s) for z, s in V if z is not None]
        if not V: continue
        for i, kap in enumerate(KAPPAS):
            lam = n1 / (n1 + kap); S = lam * S1 + (1 - lam) * h.Spool; Pi = np.linalg.pinv(S); ld = np.linalg.slogdet(S)[1]
            ll[i] += sum((-0.5 * (np.einsum("ni,ij,nj->n", z - (a1 + m.b * s), Pi, z - (a1 + m.b * s)) + ld)).sum() for z, s in V)
    return KAPPAS[int(np.argmax(ll))]

ACC20, PK20, KAP20, ERRS20 = defaultdict(list), defaultdict(list), [], []
for sname, (gal, val, tst) in SPLITS20.items():
    for new, strangers in tqdm(FOLDS20, desc=sname):
        try:
            known_keys = [k for k in keys(gal) if k[0] not in set(new) | set(strangers)]
            H = {n: Hier20(known_keys, new, n) for n in [256, 512]}
            ref = H[512].m; reg = list(ref.cls); known = [c for c in reg if SER[c] not in new]; ni = [c for c in reg if SER[c] in new]
            si = [S2I[h] for h in strangers]; Pp_ = np.linalg.pinv(H[512].Spool)
            dist = lambda u, v: float((ref.a[u] - ref.a[v]) @ Pp_ @ (ref.a[u] - ref.a[v]))
            look_new = {t: min((o for o in reg if o != t), key=lambda o: dist(t, o)) for t in ni}        # labelling only
            close_str = {}
            for h in strangers:
                G = [zwin(ref, k, 64) for k in keys(gal) if k[0] == h]; G = [(z, s) for z, s in G if z is not None]
                if G:
                    ah = np.stack([z.mean(0) for z, _ in G]).mean(0) - ref.b * np.mean([s for _, s in G])
                    close_str[S2I[h]] = min(reg, key=lambda c: float((ah - ref.a[c]) @ Pp_ @ (ah - ref.a[c])))
            risk = {c: min(dist(c, o) for o in reg if o != c) for c in reg}; nhi = int(np.ceil(len(reg) / 3))
            hi_risk = set(sorted(reg, key=risk.get)[:nhi]); rng = np.random.default_rng(1000 + len(KAP20))
            LAM = {}
            for n in [256, 512]:
                kap = choose_kappa(H[n], known, known_keys, val); KAP20.append(dict(split=sname, packets=n, kappa=kap,
                    lam_known=np.mean([H[n].nwin[c] / (H[n].nwin[c] + kap) for c in known]), lam_new=np.mean([H[n].nwin[c] / (H[n].nwin[c] + kap) for c in ni])))
                LAM[("H1", n)] = {c: 0.0 for c in reg}; LAM[("H2", n)] = {c: 0.5 for c in reg}
                LAM[("H2a", n)] = {c: H[n].nwin[c] / (H[n].nwin[c] + kap) for c in reg}
                LAM[("K4", n)] = {c: float(rng.uniform(0, 1)) for c in reg}
            datas = [("development", None)] + ([("UNTOUCHED", tst)] if HAS_UNTOUCHED else [])
            for dname, ud in datas:
                T = {}
                for (nm, n), lam in LAM.items():
                    H[n].set_lambda(lam); TH, RAD = calibrate(H[n], val, known); T[(nm, n)] = acc_table(H[n], TH, RAD, tst, ud)
                POL = {}
                for n in [256, 512]:
                    POL[f"H1 drift transfer | {n}"] = (("H1", n), None); POL[f"H2 fixed 1/2 | {n}"] = (("H2", n), None)
                    POL[f"H2a ADAPTIVE shrinkage | {n}"] = (("H2a", n), None); POL[f"K4 control: random lambda | {n}"] = (("K4", n), None)
                POL["H3a FULL: adaptive + risk-aware (256/512)"] = ("H2a", hi_risk)
                for i in range(10): POL[f"K3 control: adaptive + random evidence #{i}"] = ("H2a", set(rng.choice(reg, nhi, replace=False)))
                for pname, (spec, hi) in POL.items():
                    if hi is None: A = lambda r, t, s_=spec: T[s_].get(r, {}).get(t); pk = spec[1]
                    else: A = lambda r, t, s_=spec, h_=hi: T[(s_, 512 if t in h_ else 256)].get(r, {}).get(t); pk = np.mean([512 if c in hi else 256 for c in reg])
                    def add(what, pairs):
                        v = [A(r, t) for r, t in pairs]; v = [x for x in v if x is not None]
                        if v: ACC20[(dname, sname, pname, what)].append(np.mean(v, 0))
                    add("GAR NEW radios", [(c, c) for c in ni]); add("GAR known radios", [(c, c) for c in known])
                    add("stranger -> any radio", [(h, t) for h in si for t in reg]); add("stranger -> closest radio", list(close_str.items()))
                    add("known -> new radio", [(r, t) for r in known for t in ni]); add("new -> new radio", [(r, t) for r in ni for t in ni if r != t])
                    add("look-alike -> new radio", [(look_new[t], t) for t in ni])
                    PK20[(dname, sname, pname)].append(pk)
        except Exception as e:
            ERRS20.append((sname, tuple(new), repr(e))); traceback.print_exc(limit=1)
rows = []
for (dname, sname, pname, what), L in ACC20.items():
    M_ = np.mean(L, 0) * 100; grp = pname.split(" #")[0]
    for i, f in enumerate(FARS20):
        for j, q in enumerate(GQ20): rows.append(dict(data=dname, split=sname, policy=grp, what=what, far=f, gate=q, accepted=M_[i, j],
                                                     mean_packets=np.mean(PK20[(dname, sname, pname)])))
E20 = pd.DataFrame(rows).groupby(["data", "split", "policy", "what", "far", "gate"], sort=False).mean().reset_index()
E20.to_csv(os.path.join(WORK, "E20_adaptive_shrinkage.csv")); K20 = pd.DataFrame(KAP20)
print(f"E20 finished: {len(E20)} rows saved, {len(ERRS20)} folds failed", ERRS20[:3])
print("\nkappa chosen on VALIDATION (median over folds) and the resulting average weight on the radio's OWN spread:")
print(K20.groupby(["split", "packets"]).agg(kappa_median=("kappa", "median"), lam_known=("lam_known", "mean"), lam_new=("lam_new", "mean")).round(3).to_string())

WHAT = ["GAR NEW radios", "GAR known radios", "stranger -> any radio", "stranger -> closest radio", "known -> new radio", "new -> new radio", "look-alike -> new radio"]
ORDER = list(dict.fromkeys(E20.policy))
for dname in (["UNTOUCHED"] if HAS_UNTOUCHED else []) + ["development"]:
    d = E20[(E20.data == dname) & (E20.far == 0.001) & (E20.gate == 0.99)]
    Tb = d.pivot_table(index=["split", "policy"], columns="what", values="accepted", sort=False)[WHAT]
    Tb["mean_packets"] = d.groupby(["split", "policy"], sort=False).mean_packets.mean()
    print(f"\n=== E20 [{dname}] (a) USUAL OPERATING POINT (0.1 % val FAR, gate 99 %) — new radios from ONE recording (%) ===")
    print(Tb.reindex([(s, p) for s in SPLITS20 for p in ORDER]).round(2).to_string())
DATA = "UNTOUCHED" if HAS_UNTOUCHED else "development"
for sname in SPLITS20:
    d = E20[(E20.data == DATA) & (E20.split == sname)]; out = {}
    for x in [85, 80, 75]:
        for p in ORDER: out[(f"NEW-radio GAR >= {x} %", p)] = {w: frontier19(d, p, w, x) for w in WHAT[2:]}
    print(f"\n=== E20 [{DATA} | {sname}] (b) SAME GAR for NEW radios: lowest attack acceptance (%) (nan = GAR not reachable) ===")
    print(pd.DataFrame(out).T.round(2).to_string())
print("\nH2a is supported if it keeps most of H2's drop in look-alike attacks while recovering the new radios' GAR, and beats K4 (random lambda).")
