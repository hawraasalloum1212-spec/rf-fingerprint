"""E31. Privacy: can two networks link the same radio across their protected fingerprint databases?

Two networks each store one template per radio (its mean cleaned, whitened fingerprint), protected with their OWN secret
key. An attacker holding both databases tries to match radios across them using only the GEOMETRY of each database
(every template's distances to the others), solved as an assignment problem. Protections:
  none | orthogonal key (rotation per network) | DPGO (non-orthogonal W per network: stored t' = tW, probe x' = xW^(-T),
  so every probe-template score x.t is preserved exactly while template-template geometry changes)
  | per-device key: every stored template has its OWN random shift s_i and rotation Q_i, t' = (t + s_i) Q_i; a probe is
  transformed with the key of the identity it CLAIMS (the device announces it), x' = (x + s_i) Q_i, so the verification
  distance |x - t| is preserved exactly, but the stored templates share no geometry (the shift also hides each norm)
Attackers: naive (raw distances) and whitening (each database first normalized by its own template covariance, which
undoes any linear key up to a rotation). Scenarios: the two networks see the same distances (other run) or different
distances; full overlap (16 radios in both) or partial (12 each, 8 shared; 30 random draws). Chance = 1 / radios in B.
Also with and without drift removal: does making fingerprints stable across distances make them MORE linkable?
PASS BAR (fixed before running), different distances, full overlap, final system (k = 3): the threat exists (without
protection the best attacker links more than 2 x chance), the protection keeps every score identical (max error < 1e-6),
and with it the BEST attacker (naive or whitening) links at most 2 x chance. Checked for DPGO and for the per-device key.
"""
assert "MV" in globals(), "run N0 first"
from scipy.optimize import linear_sum_assignment
N31 = 256; rng31 = np.random.default_rng(31)
NETS31 = {"same distances, other run": (([2, 14, 26, 50, 62], (1,)), ([2, 14, 26, 50, 62], (2,))),
          "different distances": (([2, 8, 14, 20, 26], (1, 2)), ([38, 44, 50, 56, 62], (1, 2)))}
def isqrt31(C):
    w, U = np.linalg.eigh(C); w = np.where(w > 1e-9 * w.max(), w, np.inf); return U @ np.diag(1 / np.sqrt(w)) @ U.T
def network31(dists, runs, k_dirs):
    m = MV(keys(dists, runs), N31, k_dirs=k_dirs); w, U = np.linalg.eigh(m.P); Wh = U @ np.diag(np.sqrt(np.clip(w, 0, None)))
    return m, Wh, {SER[c]: m.a[c] @ Wh for c in m.cls}
def protect31(T, kind):
    d = len(next(iter(T.values())))
    if kind == "per-device key":
        K = {r: (np.linalg.qr(rng31.standard_normal((d, d)))[0], 3.0 * rng31.standard_normal(d)) for r in T}
        return {r: (t + K[r][1]) @ K[r][0] for r, t in T.items()}, K
    if kind == "none": K = np.eye(d)
    elif kind == "orthogonal key": K = np.linalg.qr(rng31.standard_normal((d, d)))[0]
    else: K = rng31.standard_normal((d, d)) / np.sqrt(d) + np.eye(d)          # DPGO: invertible, not orthogonal
    return {r: t @ K for r, t in T.items()}, K
def link31(TA, TB, attacker):
    ra, rb = sorted(TA), sorted(TB); A_, B_ = np.stack([TA[r] for r in ra]), np.stack([TB[r] for r in rb])
    if attacker == "whitening":
        A_ = (A_ - A_.mean(0)) @ isqrt31(np.cov(A_.T)); B_ = (B_ - B_.mean(0)) @ isqrt31(np.cov(B_.T))
    sig = lambda X: np.sort(np.linalg.norm(X[:, None] - X[None], axis=2), 1)[:, 1:]
    SA, SB = sig(A_), sig(B_); L = min(SA.shape[1], SB.shape[1]); cost = np.linalg.norm(SA[:, None, :L] - SB[None, :, :L], axis=2)
    i, j = linear_sum_assignment(cost); shared = set(ra) & set(rb)
    return 100 * np.mean([ra[a] == rb[b] for a, b in zip(i, j) if ra[a] in shared]) if shared else np.nan
rows31, err31 = [], 0.0
for nname, ((dA, rA), (dB, rB)) in NETS31.items():
    for k_dirs in (0, 3):
        mA, WA, TA = network31(dA, rA, k_dirs); mB, WB, TB = network31(dB, rB, k_dirs)
        for prot in ["none", "orthogonal key", "DPGO", "per-device key"]:
            for rep in range(10):
                PA, KA = protect31(TA, prot); PB, KB = protect31(TB, prot)
                if prot in ("DPGO", "per-device key") and rep == 0:        # scores preserved exactly? (probe windows of network B)
                    for k in keys(dB, rB)[:20]:
                        X = mB.project(k) @ WB
                        if not len(X): continue
                        r = k[0]; t, tp = TB[r], PB[r]
                        if prot == "DPGO":
                            xp = X @ np.linalg.inv(KB).T; err31 = max(err31, float(np.abs(X @ t - xp @ tp).max()))
                        else:                                                # distance to the claimed template, rotated with the claim's key
                            Q, sh = KB[r]; xp = (X + sh) @ Q; err31 = max(err31, float(np.abs(((X - t) ** 2).sum(1) - ((xp - tp) ** 2).sum(1)).max()))
                for attacker in ["naive", "whitening"]:
                    rows31.append(dict(networks=nname, drift_removal=f"k = {k_dirs}", protection=prot, attacker=attacker, overlap="full (16 / 16)",
                                       linked=link31(PA, PB, attacker), chance=100 / len(PB)))
                    radios = list(SER); rng31.shuffle(radios); shared, a_only, b_only = radios[:8], radios[8:12], radios[12:16]
                    pa = {r: PA[r] for r in shared + a_only if r in PA}; pb = {r: PB[r] for r in shared + b_only if r in PB}
                    rows31.append(dict(networks=nname, drift_removal=f"k = {k_dirs}", protection=prot, attacker=attacker, overlap="partial (8 of 12 shared)",
                                       linked=link31(pa, pb, attacker), chance=100 / len(pb)))
    print(f"E31 {nname} done")
E31 = pd.DataFrame(rows31); E31.to_csv(os.path.join(N_OUT, "E31_cross_network_linkage.csv"), index=False)
print("\n=== E31. Radios correctly linked across the two networks (%), mean over draws ===")
T31 = E31.groupby(["networks", "overlap", "drift_removal", "protection", "attacker"], sort=False)[["linked", "chance"]].mean().round(1)
display(T31.unstack("attacker"))
print(f"DPGO and per-device key: largest change of any probe-template score: {err31:.2e} (must be ~0)")
best31 = lambda p_: max(float(T31.loc[("different distances", "full (16 / 16)", "k = 3", p_, a), "linked"]) for a in ["naive", "whitening"])
threat31, dpgo31, pdk31 = best31("none"), best31("DPGO"), best31("per-device key")
print(f"best attacker, different distances, full overlap, k = 3: unprotected {threat31:.1f} %, DPGO {dpgo31:.1f} %, per-device key {pdk31:.1f} %, chance {100 / 16:.1f} %")
PASS31 = err31 < 1e-6 and threat31 > 2 * 100 / 16 and dpgo31 <= 2 * 100 / 16
PASS31b = err31 < 1e-6 and threat31 > 2 * 100 / 16 and pdk31 <= 2 * 100 / 16
print("PASS, DPGO (a real linkage threat, every score preserved, the best attacker stopped):", PASS31)
print("PASS, per-device key (same bar):", PASS31b)
