"""S2 on MEASURED channels: RIS challenge-response against a spoofer with a perfect hardware copy, using BRISC.

Every channel here is MEASURED (BRISC: real RIS, real room, 9 transmitter positions, about 10,000 RIS configurations).
Only the attacker's behaviour is modelled, as in the ORACLE spoofing experiments (E13, E32):
  the genuine device sits at position i: enrolled channel = mean of early frames of each RIS state; an attempt = a LATER
      single measured frame (so real noise and real drift over time are included)
  attacker elsewhere   = a real measured frame from another position j (a perfect hardware copy: only the place differs)
  pre-distorting       = the same, multiplied by the filter that makes its DEFAULT-state channel look like position i's
                         (it knows both channels in the default state: a strong attacker)
Checks: static (default state) | 1, 2, 4 random secret states (absolute) | 2, 4 random secret pairs (differential)
Threshold: 99 % of genuine attempts pass, set on half of the later frames and tested on the other half.
Run:  python brisc/brisc_challenge_response.py /content/drive/MyDrive/brisc_s2.npz
"""
import sys, numpy as np, pandas as pd
z = np.load(sys.argv[1]); REF, ATT, POS = z["ref"], z["att"], list(z["positions"]); rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
NP, NC, NA, _ = ATT.shape; DEFAULT = 0
match = lambda a, b: float(np.abs(np.vdot(b, a)) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
def frame(p, c, half):
    """one measured later frame of position p, RIS state c; half 0 sets thresholds, half 1 is the test"""
    ok = [k for k in range(NA) if np.isfinite(ATT[p, c, k]).all() and (k % 2 == half)]
    return ATT[p, c, rng.choice(ok)] if ok else None
CHECKS = {"static (default state)": ("abs", None), "1 random secret state": ("abs", 1), "2 random secret states": ("abs", 2),
          "4 random secret states": ("abs", 4), "differential, 2 secret pairs": ("diff", 2), "differential, 4 secret pairs": ("diff", 4)}
def attempt(i, src, kind, M, half, pre=False):
    """claimed device at position i; the signal comes from position src (src == i: genuine)"""
    P = REF[i, DEFAULT] / REF[src, DEFAULT] if pre else 1.0
    if kind == "abs":
        states = [DEFAULT] if M is None else rng.choice(NC, M, replace=False); sc = []
        for s in states:
            f = frame(src, s, half)
            if f is None: return np.nan
            sc.append(match(f * P, REF[i, s]))
        return min(sc)
    sc = []
    for _ in range(M):
        a_, b_ = rng.choice(NC, 2, replace=False); fa, fb = frame(src, a_, half), frame(src, b_, half)
        if fa is None or fb is None: return np.nan
        sc.append(match((fa - fb) * P, REF[i, a_] - REF[i, b_]))
    return min(sc)
rows = []
for name, (kind, M) in CHECKS.items():
    gv = [attempt(i, i, kind, M, 0) for i in range(NP) for _ in range(100)]; thr = np.nanquantile(gv, 0.01)
    g = [attempt(i, i, kind, M, 1) for i in range(NP) for _ in range(100)]
    o = [attempt(i, j, kind, M, 1) for i in range(NP) for j in range(NP) if j != i for _ in range(15)]
    pdist = [attempt(i, j, kind, M, 1, pre=True) for i in range(NP) for j in range(NP) if j != i for _ in range(15)]
    acc = lambda v: 100 * float(np.nanmean(np.array(v) >= thr))
    rows.append(dict(check=name, genuine_accepted=acc(g), attacker_other_place=acc(o), attacker_pre_distorting=acc(pdist)))
T = pd.DataFrame(rows).round(2); print(f"=== S2 on MEASURED BRISC channels: {NP} positions x {NC} RIS states ({z['antenna']} antenna) (%) ===")
print(T.to_string(index=False)); T.to_csv(sys.argv[1].replace(".npz", f"_S2_seed{rng.bit_generator.state['state']['state'] % 1000}.csv"), index=False)
print("measured: every channel, its noise and its drift over time. modelled: only the attacker (another position, + pre-distortion).")
