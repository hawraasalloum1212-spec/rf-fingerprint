"""G1b (v2, with error log). DOES THE GRAPH MATTER? Confusability-graph neighbourhood verification vs RANDOM neighbours

Stage G1b of the ORACLE authentication pipeline (stage 55 of 82 in run order).
Source: notebook cell(s) 84. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== G1b (v2, with error log). DOES THE GRAPH MATTER? Confusability-graph neighbourhood verification vs RANDOM neighbours =====================
# This cell tests whether the GRAPH is what makes stage 2 work (the key ablation a professor / reviewer will ask for):
#   graph K = 1 / 3 / 5 : stage-2 directions separate A from its K nearest neighbours in the confusability graph (enrollment only)
#   random K = 3        : SAME procedure, but A's "neighbours" are 3 random registered radios  -> control
# Every system has ONE knob q (stage-1 gate and stage-2 radius both set to cover q of genuine validation windows), swept over the same
# values, so no system gets extra tuning freedom; results are compared AT THE SAME GAR (interpolated). Both splits, 256 & 512 packets.
assert all(v in globals() for v in ["M10", "Stage2"]), "run E10 (v2) and G1 first"
import zlib
class Stage2N(Stage2):
    """Stage2 with a chosen neighbour rule: 'graph' (K nearest in the confusability graph) or 'random' (K random registered radios)"""
    def __init__(self, m, ks, K=3, mode="graph"):
        super().__init__(m, ks, K)
        if mode == "random":
            G = [(feats(k, repS, m.n, max(1, m.n // 8)), k) for k in ks]; G = [(g, k) for g, k in G if len(g) and np.isfinite(SNR(k))]
            U = {c: [] for c in m.cls}
            for g, k in G: U[S2I[k[0]]].append(m.sc.transform(g) @ m.Pp - m.b * SNR(k))
            U = {c: np.concatenate(v) for c, v in U.items()}
            for c in m.cls:
                rng_ = np.random.default_rng(zlib.crc32(f"{c}-{sorted(m.cls)}".encode())); nb = list(rng_.choice([o for o in m.cls if o != c], K, replace=False))
                grp = [c] + nb; X = np.concatenate([U[o] for o in grp]); y = np.concatenate([np.full(len(U[o]), o) for o in grp])
                W = LDA_(solver="eigen", shrinkage="auto").fit(X, y).scalings_[:, :len(grp) - 1]
                v = (U[c] - m.a[c]) @ W; self.W[c] = W; self.Pv[c] = np.linalg.pinv(LedoitWolf().fit(v).covariance_); self.nb[c] = nb
VARS = {"graph K=1": (1, "graph"), "graph K=3": (3, "graph"), "graph K=5": (5, "graph"), "random K=3 (control)": (3, "random")}
QS1 = [0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999, 0.9999]
SPLITS = {"paper split": ([2, 14, 26, 50, 62], [38], [8, 20, 32, 44, 56]), "confirmation split": ([8, 26, 44, 62], [32], [14, 20, 38, 50, 56])}
a58, a79 = S2I["3123D58"], S2I["3123D79"]; TWIN_OF = {a58: a79, a79: a58}; RB, ERRS = [], []
import traceback
def g1b_round(sname, gal, val, tst, n_, h):
    hi = S2I[h]; oc = np.arange(len(SER)) != hi; enr = [k for k in keys(gal) if k[0] != h]
    ref = M10(enr, n_, False); Gh = [g for g in (feats(k, repS, n_, max(1, n_ // 8)) for k in keys(gal) if k[0] == h) if len(g)]
    zh = ref.sc.transform(np.concatenate(Gh)).mean(0); m = M10(enr, n_, True); yv, Sv, Dv = m.run(val); yt, St, Dt = m.run(tst)
    S2 = {vn: Stage2N(m, enr, K, md) for vn, (K, md) in VARS.items()}; E = {vn: (s.dist(val), s.dist(tst)) for vn, s in S2.items()}
    dist = {c: float((zh - ref.a[c]) @ ref.P @ (zh - ref.a[c])) for c in ref.cls}; nn1 = min(dist, key=dist.get)          # labelling only
    kv = yv != hi; kn = yt != hi
    if not (~kn).any() or not kn.any(): raise RuntimeError("no attacker or no genuine test windows")
    yv_, Sv_, Dv_ = yv[kv], Sv[kv], Dv[kv]; iv = np.arange(len(yv_))
    mkv = np.ones_like(Sv_, bool); mkv[iv, yv_] = False; mkv[:, hi] = False; tau = thr_for_far(Sv_[mkv], 0.001)
    tau = np.nextafter(0, 1) if tau <= 0 else tau; own1 = Dv_[iv, yv_]; out = []
    for q in QS1:
        A1 = (St >= tau) & (Dt <= np.quantile(own1, q))
        out.append(dict(split=sname, packets=n_, attacker=h, system="stage 1 only (current system)", q=q, **recg(A1, yt, kn, oc, nn1, hi)))
        for vn in VARS:
            Ev, Et = E[vn]; own2 = Ev[kv][iv, yv_]
            out.append(dict(split=sname, packets=n_, attacker=h, system=vn, q=q, **recg(A1 & (Et <= np.quantile(own2, q)), yt, kn, oc, nn1, hi)))
    return out
for sname, (gal, val, tst) in SPLITS.items():
    for n_ in [256, 512]:
        for h in tqdm(SER, desc=f"G1b {sname[:5]} | {n_}"):
            try: RB += g1b_round(sname, gal, val, tst, n_, h)
            except Exception as e: ERRS.append(f"{sname} | {n_} | {h} | " + traceback.format_exc()[-600:])
pd.DataFrame(RB).to_csv(os.path.join(WORK, "G1b_graph_ablation.csv"), index=False)
print(f"G1b finished: {len(RB)} result rows saved, {len(ERRS)} rounds failed")
if ERRS: print("FIRST ERROR:\n" + ERRS[0])
G1B = pd.DataFrame(RB)
P = G1B.groupby(["split", "packets", "system", "q"], sort=False)[["known_GAR", "insider_FAR", "unknown_FAR", "lookalike_closest1", "twin"]].mean().reset_index()
print("=== G1b (a). OPERATING POINT q = 0.99 (pre-set) — averaged over 16 unknown attackers (%) ===")
print(P[P.q == 0.99].set_index(["split", "packets", "system"])[["known_GAR", "insider_FAR", "unknown_FAR", "lookalike_closest1", "twin"]].round(2).to_string())
TG = [78, 80, 82, 84, 86, 88, 90]; rows = []
for (sn, n_, sy), c in P.groupby(["split", "packets", "system"], sort=False):
    c = c.sort_values("known_GAR"); row = dict(split=sn, packets=n_, system=sy)
    for t in TG:
        ok = c.known_GAR.min() <= t <= c.known_GAR.max()
        for mt in ["unknown_FAR", "lookalike_closest1", "twin"]: row[f"{mt}@{t}"] = np.interp(t, c.known_GAR, c[mt]) if ok else np.nan
    rows.append(row)
FR = pd.DataFrame(rows).set_index(["split", "packets", "system"])
for mt in ["unknown_FAR", "lookalike_closest1", "twin"]:
    print(f"\n=== G1b (b). AT THE SAME GAR — {mt} (%); lower = better; blank = GAR not reachable ===")
    print(FR[[c for c in FR.columns if c.startswith(mt)]].round(2).to_string())
print("\n-> the GRAPH matters if 'graph K=3' is clearly lower than 'random K=3 (control)' in both splits;")
print("   the method helps if the graph rows are lower than 'stage 1 only (current system)'.")

# ---- figure for the paper: the confusability graph (all 16 radios registered, paper split, 512 packets) with each radio's K=3 neighbourhood ----
import matplotlib.pyplot as plt, warnings
from sklearn.manifold import MDS
warnings.filterwarnings("ignore", category=FutureWarning)
mF = M10(keys([2, 14, 26, 50, 62]), 512, True); cl = mF.cls; Mu = np.stack([mF.a[c] for c in cl])
Dm = np.array([[float((Mu[i] - Mu[j]) @ mF.P @ (Mu[i] - Mu[j])) for j in range(len(cl))] for i in range(len(cl))])
pos = MDS(n_components=2, dissimilarity="precomputed", random_state=0).fit_transform(np.sqrt(Dm))
nbF = {i: list(np.argsort(Dm[i])[1:4]) for i in range(len(cl))}; risk = np.array([np.sort(Dm[i])[1] for i in range(len(cl))])
fig, ax = plt.subplots(figsize=(7.5, 6.5))
for i in range(len(cl)):
    for j in nbF[i]:
        w = 1 / (1 + Dm[i, j]); ax.plot(*zip(pos[i], pos[j]), "-", color="0.45", lw=0.5 + 6 * w / (1 / (1 + Dm[Dm > 0].min())), alpha=0.7, zorder=1)
sc_ = ax.scatter(pos[:, 0], pos[:, 1], s=420, c=-risk, cmap="Reds", edgecolors="k", zorder=2)
for i, c in enumerate(cl): ax.annotate(SER[c][-4:], pos[i], ha="center", va="center", fontsize=8, zorder=3)
ax.set_title("Confusability graph (each radio -> its 3 nearest neighbours)\ndarker node = closer look-alike; thicker edge = more similar", fontsize=10)
ax.set_xticks([]); ax.set_yticks([]); plt.tight_layout(); plt.savefig(os.path.join(WORK, "G1b_confusability_graph.png"), dpi=200); plt.show()
