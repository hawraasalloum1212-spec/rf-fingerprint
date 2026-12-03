"""E34. Private AND fast: a stage-wise per-device key that keeps certified early rejection (E30) on protected templates (E31)

E30 (PASS) rejects most strangers from the cheap traits, with a proof that no decision changes. E31 (PASS) makes stored
templates unlinkable with a per-device key t' = (t + s_i) Q_i. But the two do not combine: a full rotation Q_i mixes all
traits, so the distance on the FIRST traits can no longer be read from protected values, and early rejection is lost.
The design tested here makes them compatible:
  1. whiten the traits with the Cholesky factor of their covariance, traits ordered by measurement stage. Then the
     squared distance over the first j stages' coordinates EQUALS the partial Mahalanobis distance of E30 (the leading
     block of a Cholesky factor is the Cholesky factor of the leading block), so every prefix is a valid bound;
  2. protect each template with a random shift s_i and a BLOCK-DIAGONAL rotation Q_i, one random rotation per stage.
     A rotation inside a block keeps that block's length, so every stage prefix, and therefore every early rejection and
     every final decision, is preserved EXACTLY on protected templates.
Compared: no protection | full per-device key (E31) | stage-wise key | ablations: stage rotations only, shift only.
(1) decisions and speed: final system without drift removal (k = 0, as E30), open set (new radios from one recording,
    strangers), never-enrolled distances, 256 frames, paper split, first 10 folds. The keys are kept apart from the
    templates (as in E31); every distance is computed with the key of the template it is compared to.
(2) linkage: two networks at different distances, 16 radios each, naive and whitening attackers (as E31), 10 key draws.
PASS BAR (fixed before running): with the stage-wise key, zero decisions changed, zero early rejections of a claim that
would be accepted, the same share of strangers rejected before the IQ stage as without protection, and the best
attacker links at most 2 x chance (12.5 %).
"""
assert "MV" in globals() and TRAITS is not None, "run N0 first"
from scipy.optimize import linear_sum_assignment
N34 = 256; rng34 = np.random.default_rng(34); nm34 = {n: i for i, n in enumerate(CF2_NAMES)}
STAGES34 = [("1 CFO (cyclic prefix)", ["cfo_cp_khz"]), ("2 + CFO (pilots)", ["cfo_fine_khz"]), ("3 + LO leakage", ["lo_leak_re", "lo_leak_im"]),
            ("4 + IQ imbalance", ["iq_ratio_re", "iq_ratio_im", "iq_ratio_abs"]), ("5 + drift traits (all)", None)]
order34, bounds34 = [], []
for _, add in STAGES34:
    add = [CF2_NAMES[t] for t in TRAITS] if add is None else add
    order34 += [nm34[a] for a in add if a in nm34 and nm34[a] in TRAITS and nm34[a] not in order34]; bounds34.append(len(order34))
blocks34 = [(0 if i == 0 else bounds34[i - 1], b) for i, b in enumerate(bounds34)]; d34 = len(order34)
PROT34 = ["no protection", "full per-device key (E31)", "stage-wise key (new)", "stage rotations only", "shift only"]
def whiten34(m):
    """row vector z -> z @ W gives Cholesky coordinates in stage order"""
    return np.linalg.inv(np.linalg.cholesky(m.C[np.ix_(order34, order34)])).T
def keys34(radios, kind):
    K = {}
    for r in radios:
        s = 3.0 * rng34.standard_normal(d34) if kind in ("full per-device key (E31)", "stage-wise key (new)", "shift only") else np.zeros(d34)
        Q = np.eye(d34)
        if kind == "full per-device key (E31)": Q = np.linalg.qr(rng34.standard_normal((d34, d34)))[0]
        if kind in ("stage-wise key (new)", "stage rotations only"):
            for a, b in blocks34: Q[a:b, a:b] = np.linalg.qr(rng34.standard_normal((b - a, b - a)))[0]
        K[r] = (s, Q)
    return K
def protect34(T, kind):
    if kind == "no protection": return dict(T), None
    K = keys34(list(T), kind); return {r: (t + K[r][0]) @ K[r][1] for r, t in T.items()}, K
def prefix34(Zw, PT, K, cls):
    """squared distance of every probe to every PROTECTED template, cumulative per stage: [n, classes, stages]"""
    out = np.zeros((len(Zw), len(cls), len(blocks34)))
    for j, c in enumerate(cls):
        x = Zw if K is None else (Zw + K[c][0]) @ K[c][1]                 # the probe, transformed with that template's key
        sq = (x - PT[c]) ** 2; out[:, j] = np.cumsum(np.stack([sq[:, a:b].sum(1) for a, b in blocks34], 1), 1)
    return out
def decide34(P, cal):
    D = P[..., -1]; L = -0.5 * D; L = L - L.max(1, keepdims=True); S = np.exp(L); S /= S.sum(1, keepdims=True)
    return (S >= cal["TH"]) & (D <= cal["RAD"])
def windows34(m, W, ds):
    Ys, Zs = [], []
    for k in keys(ds):
        Z = m.project(k)
        if len(Z) and np.isfinite(Z).all(): Zs.append(Z[:, order34] @ W); Ys.append(np.full(len(Z), S2I[k[0]]))
    return np.concatenate(Zs), np.concatenate(Ys)

# ---------------- (1) decisions and speed ----------------
gal, val, tst = NSPLITS["paper split"]; rows34, chk = [], {p: dict(changed=0, unsafe=0, prefix_err=0.0) for p in PROT34}
for fi, (new, strangers) in enumerate(tqdm(NFOLDS[:10], desc="E34 (1) decisions and early rejection")):
    known = [k for k in keys(gal) if k[0] not in set(new) | set(strangers)]
    m = MV(known, N34, k_dirs=0)
    for h in new: m.enroll(h)
    W = whiten34(m); cls = list(m.cls); T = {c: m.a[c][order34] @ W for c in cls}
    Zv, yv = windows34(m, W, val); kv = np.isin(yv, cls); Zv, yv = Zv[kv], yv[kv]          # thresholds: validation, unprotected
    Pv = prefix34(Zv, T, None, cls); Dv = Pv[..., -1]; Lv = -0.5 * Dv; Lv -= Lv.max(1, keepdims=True); Sv = np.exp(Lv); Sv /= Sv.sum(1, keepdims=True)
    ci = np.array([cls.index(y) for y in yv]); mk = np.ones_like(Sv, bool); mk[np.arange(len(yv)), ci] = False
    cal = dict(TH=max(thr_for_far(Sv[mk], 0.001), np.nextafter(0, 1)), RAD=float(np.quantile(Dv[np.arange(len(yv)), ci], 0.99)))
    Zt, yt = windows34(m, W, tst); P0_ = prefix34(Zt, T, None, cls); ref = decide34(P0_, cal)
    R = n_roles(m, gal, new, strangers)
    for prot in PROT34:
        PT, K = protect34(T, prot); P = prefix34(Zt, PT, K, cls); fin = decide34(P, cal)
        chk[prot]["changed"] += int((fin != ref).sum()); chk[prot]["prefix_err"] = max(chk[prot]["prefix_err"], float(np.abs(P - P0_).max()))
        stage = np.full(P.shape[:2], len(blocks34), int)
        for si in range(len(blocks34) - 1)[::-1]: stage[P[..., si] > cal["RAD"]] = si + 1
        chk[prot]["unsafe"] += int(((stage < len(blocks34)) & ref).sum())         # rejected early although the true decision is accept
        for g, pairs in n_groups(R):
            if not g.startswith("stranger"): continue
            v = [np.mean(stage[yt == r, cls.index(t)] <= 3) for r, t in pairs if (yt == r).any() and t in cls]
            rows34.append(dict(fold=fi, protection=prot, group=g, rejected_before_IQ=100 * float(np.mean(v)) if v else np.nan))
A34 = pd.DataFrame(rows34).groupby(["protection", "group"], sort=False).rejected_before_IQ.mean().unstack("group").round(1)
for p in PROT34:
    for c_ in ["changed", "unsafe", "prefix_err"]: A34.loc[p, {"changed": "final decisions changed", "unsafe": "unsafe early rejections",
                                                               "prefix_err": "largest stage-distance error"}[c_]] = chk[p][c_]
print("=== E34 (1) strangers rejected before the IQ stage (%), and decision checks, 10 folds, open set, 256 frames ===")
print(A34.to_string()); A34.to_csv(os.path.join(N_OUT, "E34_decisions_and_speed.csv"))

# ---------------- (2) linkage ----------------
def isqrt34(C):
    w, U = np.linalg.eigh(C); w = np.where(w > 1e-9 * w.max(), w, np.inf); return U @ np.diag(1 / np.sqrt(w)) @ U.T
def link34(TA, TB, attacker):
    ra, rb = sorted(TA), sorted(TB); A_, B_ = np.stack([TA[r] for r in ra]), np.stack([TB[r] for r in rb])
    if attacker == "whitening":
        A_ = (A_ - A_.mean(0)) @ isqrt34(np.cov(A_.T)); B_ = (B_ - B_.mean(0)) @ isqrt34(np.cov(B_.T))
    sig = lambda X: np.sort(np.linalg.norm(X[:, None] - X[None], axis=2), 1)[:, 1:]
    SA, SB = sig(A_), sig(B_); cost = np.linalg.norm(SA[:, None] - SB[None], axis=2); i, j = linear_sum_assignment(cost)
    return 100 * np.mean([ra[a] == rb[b] for a, b in zip(i, j)])
nets = []
for ds_ in ([2, 8, 14, 20, 26], [38, 44, 50, 56, 62]):
    m = MV(keys(ds_, (1, 2)), N34, k_dirs=0); W = whiten34(m); nets.append({SER[c]: m.a[c][order34] @ W for c in m.cls})
rows = []
for prot in PROT34:
    for rep in range(10):
        PA, _ = protect34(nets[0], prot); PB, _ = protect34(nets[1], prot)
        for att in ["naive", "whitening"]: rows.append(dict(protection=prot, attacker=att, linked=link34(PA, PB, att)))
B34 = pd.DataFrame(rows).groupby(["protection", "attacker"], sort=False).linked.mean().unstack("attacker").round(1)
B34["best attacker"] = B34.max(axis=1); B34["chance"] = round(100 / 16, 1)
print("\n=== E34 (2) radios linked across two networks (%), different distances, 16 radios, 10 key draws ===")
print(B34.to_string()); B34.to_csv(os.path.join(N_OUT, "E34_linkage.csv"))
sw, nop = "stage-wise key (new)", "no protection"
PASS34 = (chk[sw]["changed"] == 0 and chk[sw]["unsafe"] == 0 and chk[sw]["prefix_err"] < 1e-6
          and abs(A34.loc[sw, "stranger -> any radio"] - A34.loc[nop, "stranger -> any radio"]) < 1e-9 and B34.loc[sw, "best attacker"] <= 2 * 100 / 16)
print(f"\nfull per-device key: early rejection still valid? {chk['full per-device key (E31)']['unsafe'] == 0 and chk['full per-device key (E31)']['prefix_err'] < 1e-6}")
print("PASS (stage-wise key: every decision and every early rejection preserved exactly, linkage at most 2 x chance):", PASS34)
