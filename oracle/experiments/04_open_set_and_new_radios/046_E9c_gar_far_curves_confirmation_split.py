"""E9 (confirmation). Same curves on a fresh, never-inspected distance split (switch, run, restore)

Stage E9c of the ORACLE authentication pipeline (stage 46 of 82 in run order).
Source: notebook cell(s) 58, 59, 60. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== E9-CONFIRM (step 1 of 3): switch to a fresh, never-inspected distance split =====================
_SAVED = (D_GAL, D_VAL, D_TEST, WORK)
D_GAL, D_VAL, D_TEST = [8, 26, 44, 62], [32], [14, 20, 38, 50, 56]       # every distance changes role; all test distances lie inside the enrolled range
assert not (set(D_GAL) | set(D_VAL)) & set(D_TEST)
WORK = os.path.join(_SAVED[3], "split2"); os.makedirs(WORK, exist_ok=True)
print("confirmation split -> enrolled", D_GAL, "| validation", D_VAL, "| test", D_TEST, "| outputs in", WORK)

# ===================== E9. FAIR CHECK OF THE TWO PROMISING LEADS: full GAR-vs-FAR curves, compared AT THE SAME GAR =====================
# Leads from E7/E8: (1) removing 3 distance directions (E7), (2) shared-drift trajectory (E8), (3) both together.
# For each method we sweep the gate (from very loose to very strict) and draw its whole curve: real devices accepted vs unknown devices
# accepted (and vs the D58/D79 twin rate). A method is better only if its curve lies ABOVE the baseline curve (same GAR, fewer unknowns).
assert all(v in globals() for v in ["FrozenAbl", "Traj"]), "run E7 and E8 first"
class TrajPre(Traj):
    """trajectory model on top of a given pre-transform (e.g. the E7 projection); shared drift"""
    def __init__(self, ks, n, rep, pre):
        self.n, self.rep = n, rep; snr = lambda k: float(INFO[k]["snr_db"]); self.sc = pre
        G = [(feats(k, rep, n, max(1, n // 8)), k) for k in ks]; G = [(g, k) for g, k in G if len(g) and np.isfinite(snr(k))]
        recs = [(self.sc.transform(g), S2I[k[0]], snr(k)) for g, k in G]; self.cls = sorted({c for _, c, _ in recs})
        per = {c: (np.stack([z.mean(0) for z, cc, _ in recs if cc == c]), np.array([s for _, cc, s in recs if cc == c])) for c in self.cls}
        num = sum(((s - s.mean())[:, None] * (M - M.mean(0))).sum(0) for M, s in per.values()); den = sum(((s - s.mean()) ** 2).sum() for _, s in per.values())
        bg = num / den; self.a = {c: M.mean(0) - bg * s.mean() for c, (M, s) in per.items()}; self.b = {c: bg for c in per}
        R = np.concatenate([z - (self.a[c] + self.b[c] * s) for z, c, s in recs]); self.P = np.linalg.pinv(LedoitWolf().fit(R).covariance_)
METHODS9 = {"baseline (paper)": lambda ks, n: FrozenR(ks, n, repS),
            "remove 3 distance directions": lambda ks, n: FrozenAbl(ks, n, repS, 3),
            "shared-drift trajectory": lambda ks, n: Traj(ks, n, repS, own=False),
            "both together": lambda ks, n: TrajPre(ks, n, repS, FrozenAbl(ks, n, repS, 3).sc)}
QS = [0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999, 0.9999, None]          # gate levels; None = no gate
a58, a79 = S2I["3123D58"], S2I["3123D79"]; R11 = []
for mname, make in METHODS9.items():
    for n_ in [256, 512]:
        for h in tqdm(SER, desc=f"{mname[:22]} | {n_}", leave=False):
            hi = S2I[h]; oc = np.arange(len(SER)) != hi; m = make([k for k in keys(D_GAL) if k[0] != h], n_)
            yv, Sv, Dv = m.run(D_VAL); kv = yv != hi; yv, Sv, Dv = yv[kv], Sv[kv], Dv[kv]; iv = np.arange(len(yv))
            mkv = np.ones_like(Sv, bool); mkv[iv, yv] = False; mkv[:, hi] = False; tau = thr_for_far(Sv[mkv], 0.001)
            if tau <= 0: tau = np.nextafter(0, 1)
            own = Dv[iv, yv]; yt, St, Dt = m.run(D_TEST); i = np.arange(len(yt)); kn = yt != hi
            for q in QS:
                A = (St >= tau) & (Dt <= (np.inf if q is None else np.quantile(own, q))); U = A[~kn][:, oc]
                R11.append(dict(method=mname, packets=n_, gate="no gate" if q is None else f"{q*100:g} %", attacker=h,
                                known_GAR=A[i, yt][kn].mean() * 100, unknown_FAR=U.mean() * 100, unknown_attempts=int((~kn).sum()),
                                twin=(A[~kn][:, a79].mean() * 100 if hi == a58 else A[~kn][:, a58].mean() * 100 if hi == a79 else np.nan)))
E9 = pd.DataFrame(R11)
C9 = E9.groupby(["method", "packets", "gate"], sort=False).agg(known_GAR=("known_GAR", "mean"), unknown_FAR=("unknown_FAR", "mean"), twin_avg=("twin", "mean")).reset_index()
TARGETS = [84, 86, 88, 90, 92, 94]; OUT = []
for (mname, n_), c in C9.groupby(["method", "packets"], sort=False):
    c = c.sort_values("known_GAR"); row = dict(method=mname, packets=n_)
    for t in TARGETS:
        ok = c.known_GAR.min() <= t <= c.known_GAR.max()
        row[f"unknown FAR @ GAR {t}"] = np.interp(t, c.known_GAR, c.unknown_FAR) if ok else np.nan
        row[f"twins @ GAR {t}"] = np.interp(t, c.known_GAR, c.twin_avg) if ok else np.nan
    OUT.append(row)
M9 = pd.DataFrame(OUT).set_index(["packets", "method"]).sort_index(level=0, sort_remaining=False)
print("=== E9. AT THE SAME GAR — unknown-device FAR (%) and D58/D79 twin acceptance (%, average of both directions); blank = GAR not reachable ===")
print(M9[[f"unknown FAR @ GAR {t}" for t in TARGETS]].round(2).to_string()); print()
print(M9[[f"twins @ GAR {t}" for t in TARGETS]].round(1).to_string())
print(f"\nD58 / D79 test windows per setting: {E9[E9.attacker == '3123D58'].groupby('packets').unknown_attempts.first().to_dict()} / "
      f"{E9[E9.attacker == '3123D79'].groupby('packets').unknown_attempts.first().to_dict()}  (few windows -> twin rates are coarse)")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for (mname, n_), c in C9.groupby(["method", "packets"], sort=False):
    if n_ != 512: continue
    c = c.sort_values("known_GAR"); ax[0].plot(c.known_GAR, c.unknown_FAR, "o-", ms=3, label=mname); ax[1].plot(c.known_GAR, c.twin_avg, "o-", ms=3, label=mname)
ax[0].set_ylabel("unknown device accepted (%)"); ax[1].set_ylabel("D58/D79 twin accepted (%)")
for a_ in ax: a_.set_xlabel("real devices accepted (%)"); a_.grid(alpha=0.3); a_.legend(fontsize=8)
fig.suptitle("512 packets: lower curve = better at the same GAR"); plt.tight_layout(); plt.savefig(os.path.join(WORK, "E9_matched_gar_curves.png"), dpi=200); plt.show()
E9.to_csv(os.path.join(WORK, "E9_curves.csv"))

# ===================== E9-CONFIRM (step 3 of 3): restore the paper's split =====================
D_GAL, D_VAL, D_TEST, WORK = _SAVED
print("restored -> enrolled", D_GAL, "| validation", D_VAL, "| test", D_TEST)
