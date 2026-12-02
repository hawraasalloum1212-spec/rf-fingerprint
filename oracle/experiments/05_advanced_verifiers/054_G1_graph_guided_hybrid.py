"""G1. GRAPH-GUIDED HYBRID VERIFICATION (stage 1 = current system, stage 2 = specialised verifier for the claimed radio)

Stage G1 of the ORACLE authentication pipeline (stage 54 of 82 in run order).
Source: notebook cell(s) 71. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== G1. GRAPH-GUIDED HYBRID VERIFICATION (stage 1 = current system, stage 2 = specialised verifier for the claimed radio) =====================
# Inspired by "hybrid reranking" + "GraphRAG". For every registered identity A:
#   GRAPH   : A's 3 nearest REGISTERED neighbours (enrollment fingerprints, Mahalanobis) = the radios A is most easily confused with.
#   STAGE 2 : the directions that best separate A from those neighbours (LDA fitted on enrollment windows of A + its neighbours only),
#             and A's OWN spread along those directions. A claim for A passes stage 2 if the signal sits inside A's own spread there
#             (distance <= radius covering 99 % of genuine validation claims). These are exactly the traits that tell look-alikes apart
#             (e.g. cfo_cp separated D58/D79 perfectly in E5b), measured against how much A itself varies on them.
# Systems: stage 1 only ("both together" + 99 % gate) | stage 1 + stage 2 for EVERY identity | stage 1 + stage 2 only for the 4 riskiest
# identities in the graph ("graph-guided"). Leave-one-radio-out: the unknown attacker is never in the graph, stage 2 or any calibration.
# Compared at the operating point and AT THE SAME GAR (stage-2 radius swept vs the stage-1 gate swept). Both splits.
assert "M10" in globals(), "run E10 (v2) first"
class Stage2:
    def __init__(self, m, ks, K=3):
        G = [(feats(k, repS, m.n, max(1, m.n // 8)), k) for k in ks]; G = [(g, k) for g, k in G if len(g) and np.isfinite(SNR(k))]
        U = {c: [] for c in m.cls}
        for g, k in G: U[S2I[k[0]]].append(m.sc.transform(g) @ m.Pp - m.b * SNR(k))                    # SNR drift removed -> class mean = a_c
        U = {c: np.concatenate(v) for c, v in U.items()}
        self.nb = {c: sorted([o for o in m.cls if o != c], key=lambda o: float((m.a[c] - m.a[o]) @ m.P @ (m.a[c] - m.a[o])))[:K] for c in m.cls}
        self.risk = sorted(m.cls, key=lambda c: min(float((m.a[c] - m.a[o]) @ m.P @ (m.a[c] - m.a[o])) for o in m.cls if o != c))
        self.W, self.Pv = {}, {}
        for c in m.cls:
            grp = [c] + self.nb[c]; X = np.concatenate([U[o] for o in grp]); y = np.concatenate([np.full(len(U[o]), o) for o in grp])
            W = LDA_(solver="eigen", shrinkage="auto").fit(X, y).scalings_[:, :len(grp) - 1]
            v = (U[c] - m.a[c]) @ W; self.W[c] = W; self.Pv[c] = np.linalg.pinv(LedoitWolf().fit(v).covariance_)
        self.m = m
    def dist(self, ds):
        """stage-2 distance of every window to every claimed identity (N, 16)"""
        m = self.m; out = []
        for k in keys(ds):
            Q = feats(k, repS, m.n); s = SNR(k)
            if not len(Q) or not np.isfinite(s): continue
            u = m.sc.transform(Q) @ m.Pp - m.b * s; D = np.full((len(Q), len(SER)), np.inf)
            for c in m.cls: v = (u - m.a[c]) @ self.W[c]; D[:, c] = np.einsum("ni,ij,nj->n", v, self.Pv[c], v)
            out.append(D)
        return np.concatenate(out)
SPLITS = {"paper split": ([2, 14, 26, 50, 62], [38], [8, 20, 32, 44, 56]), "confirmation split": ([8, 26, 44, 62], [32], [14, 20, 38, 50, 56])}
a58, a79 = S2I["3123D58"], S2I["3123D79"]; TWIN_OF = {a58: a79, a79: a58}; RG = []
QSW = [0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999]
def recg(A, yt, kn, oc, nn1, hi):
    i = np.arange(len(yt)); Ah = A[~kn]; mk = (np.arange(len(SER))[None] != yt[kn][:, None]) & oc[None]
    return dict(known_GAR=A[i, yt][kn].mean() * 100, insider_FAR=A[kn][mk].mean() * 100, unknown_FAR=Ah[:, oc].mean() * 100,
                lookalike_closest1=Ah[:, nn1].mean() * 100, twin=Ah[:, TWIN_OF[hi]].mean() * 100 if hi in TWIN_OF else np.nan)
for sname, (gal, val, tst) in SPLITS.items():
    for n_ in [256, 512]:
        for h in tqdm(SER, desc=f"G1 {sname[:5]} | {n_}", leave=False):
            hi = S2I[h]; oc = np.arange(len(SER)) != hi; enr = [k for k in keys(gal) if k[0] != h]
            try:
                ref = M10(enr, n_, False); Gh = [g for g in (feats(k, repS, n_, max(1, n_ // 8)) for k in keys(gal) if k[0] == h) if len(g)]
                zh = ref.sc.transform(np.concatenate(Gh)).mean(0); m = M10(enr, n_, True); s2 = Stage2(m, enr)
                yv, Sv, Dv = m.run(val); yt, St, Dt = m.run(tst); Ev, Et = s2.dist(val), s2.dist(tst)
            except ValueError: continue
            dist = {c: float((zh - ref.a[c]) @ ref.P @ (zh - ref.a[c])) for c in ref.cls}; nn1 = min(dist, key=dist.get)       # labelling only
            kv = yv != hi; kn = yt != hi
            if not (~kn).any() or not kn.any(): continue
            yv_, Sv_, Dv_, Ev_ = yv[kv], Sv[kv], Dv[kv], Ev[kv]; iv = np.arange(len(yv_))
            mkv = np.ones_like(Sv_, bool); mkv[iv, yv_] = False; mkv[:, hi] = False; tau = thr_for_far(Sv_[mkv], 0.001)
            tau = np.nextafter(0, 1) if tau <= 0 else tau; own1, own2 = Dv_[iv, yv_], Ev_[iv, yv_]
            st1 = lambda q: (St >= tau) & (Dt <= np.quantile(own1, q)); risky = np.zeros(len(SER), bool); risky[s2.risk[:4]] = True
            for q in QSW:
                RG.append(dict(split=sname, packets=n_, attacker=h, system="stage 1 only", q=q, **recg(st1(q), yt, kn, oc, nn1, hi)))
                RG.append(dict(split=sname, packets=n_, attacker=h, system="stage 1 + stage 2 (all identities)", q=q,
                               **recg(st1(0.99) & (Et <= np.quantile(own2, q)), yt, kn, oc, nn1, hi)))
                RG.append(dict(split=sname, packets=n_, attacker=h, system="stage 1 + stage 2 (graph-guided, top-4)", q=q,
                               **recg(st1(0.99) & (~risky[None] | (Et <= np.quantile(own2, q))), yt, kn, oc, nn1, hi)))
G1 = pd.DataFrame(RG); cols = ["known_GAR", "insider_FAR", "unknown_FAR", "lookalike_closest1", "twin"]
print("=== G1 (a). OPERATING POINT (gate and stage-2 radius at 99 %) — averaged over 16 unknown attackers (%) ===")
print(G1[G1.q == 0.99].groupby(["split", "packets", "system"], sort=False)[cols].mean().round(2).to_string())
rows = []
for (sn, n_, sy), c in G1.groupby(["split", "packets", "system"], sort=False):
    c = c.groupby("q")[["known_GAR", "unknown_FAR", "lookalike_closest1", "twin"]].mean().sort_values("known_GAR"); row = dict(split=sn, packets=n_, system=sy)
    for t in [78, 80, 82, 84, 86]:
        ok = c.known_GAR.min() <= t <= c.known_GAR.max()
        for mt in ["unknown_FAR", "lookalike_closest1", "twin"]: row[f"{mt}@{t}"] = np.interp(t, c.known_GAR, c[mt]) if ok else np.nan
    rows.append(row)
MG = pd.DataFrame(rows).set_index(["split", "packets", "system"])
for mt in ["unknown_FAR", "lookalike_closest1", "twin"]:
    print(f"\n=== G1 (b). AT THE SAME GAR (stage 1: gate swept; stage 2: its radius swept) — {mt} (%); lower = better; blank = GAR not reachable ===")
    print(MG[[c for c in MG.columns if c.startswith(mt)]].round(2).to_string())
print("\ncheck: 'stage 1 only' at q = 0.99 must equal E10 (v2) 'both together | gate 99 %' (paper split 512: 87.29 / 0.33)")
G1.to_csv(os.path.join(WORK, "G1_hybrid_graph.csv"))
