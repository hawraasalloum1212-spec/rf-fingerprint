"""E10 (v2). MORE PACKETS + LOOK-ALIKE FAR: 256 / 512 / 1024 / 2048 packets, BOTH distance splits

Stage E10 of the ORACLE authentication pipeline (stage 48 of 82 in run order).
Source: notebook cell(s) 64. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== E10 (v2). MORE PACKETS + LOOK-ALIKE FAR: 256 / 512 / 1024 / 2048 packets, BOTH distance splits =====================
# Works with the current 8 M data (1024/2048 rows then have few or no windows) and with the full 20 M recordings.
# LOOK-ALIKE FAR (general, not one pair): for every unknown attacker, its look-alikes are the registered radios whose fingerprint is
# CLOSEST to its own (Mahalanobis distance in the baseline model of that round, from the attacker's ENROLLMENT-distance recordings —
# used only to label the attack, never by the system). We report acceptance when an unknown radio claims its 1 / 3 closest identities,
# and when it claims any of the others (non-look-alike), averaged over all 16 unknown attackers.
# Methods: "baseline (paper)" = LDA on the 11 traits; "both together" = 3 distance directions removed + shared-drift (SNR) reference (E9).
# Unknown-device protocol: leave-one-radio-out; threshold 0.1 % val FAR and gate radius (99 % of genuine val windows) from validation only.
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA_
from sklearn.covariance import LedoitWolf
repS = "channel-free (filter + all traits)"                                 # the paper's S3 representation (fixed, not re-selected)
def thr_for_far(imp, far):
    s = np.sort(imp)[::-1]; k = int(np.floor(far * len(s))); return np.nextafter(s[k], np.inf) if k < len(s) else -np.inf
SNR = lambda k: float(INFO[k]["snr_db"])
class M10:
    def __init__(self, ks, n, both):
        self.n = n; G = [(feats(k, repS, n, max(1, n // 8)), k) for k in ks]; G = [(g, k) for g, k in G if len(g) and np.isfinite(SNR(k))]
        X = np.concatenate([g for g, _ in G]); self.sc = StandardScaler().fit(X); d = X.shape[1]
        Zr = [(self.sc.transform(g), S2I[k[0]], SNR(k)) for g, k in G]; self.Pp = np.eye(d)
        if both:                                                            # distance directions from the enrolled recordings only
            rm = np.stack([z.mean(0) for z, _, _ in Zr]); lab = np.array([c for _, c, _ in Zr])
            dev = np.stack([rm[i] - rm[lab == lab[i]].mean(0) for i in range(len(rm))])
            V = np.linalg.svd(dev - dev.mean(0), full_matrices=False)[2][:3].T; self.Pp = np.eye(d) - V @ V.T
        Zr = [(z @ self.Pp, c, s) for z, c, s in Zr]; self.cls = sorted({c for _, c, _ in Zr})
        if both:                                                            # shared drift: reference moves with the measured SNR
            per = {c: (np.stack([z.mean(0) for z, cc, _ in Zr if cc == c]), np.array([s for _, cc, s in Zr if cc == c])) for c in self.cls}
            num = sum(((s - s.mean())[:, None] * (M - M.mean(0))).sum(0) for M, s in per.values()); den = sum(((s - s.mean()) ** 2).sum() for _, s in per.values())
            self.b = num / den; self.a = {c: M.mean(0) - self.b * s.mean() for c, (M, s) in per.items()}
            R = np.concatenate([z - (self.a[c] + self.b * s) for z, c, s in Zr]); self.P = np.linalg.pinv(LedoitWolf().fit(R).covariance_)
        else:                                                               # the paper's LDA (shared covariance, class means)
            Z = np.concatenate([z for z, _, _ in Zr]); y = np.concatenate([np.full(len(z), c) for z, c, _ in Zr])
            self.P = np.linalg.pinv(LDA_(solver="lsqr", shrinkage="auto").fit(Z, y).covariance_)
            self.a = {c: Z[y == c].mean(0) for c in self.cls}; self.b = np.zeros(d)
    def run(self, ds):
        Y, S, D = [], [], []
        for k in keys(ds):
            Q = feats(k, repS, self.n); s = SNR(k)
            if not len(Q) or not np.isfinite(s): continue
            Z = self.sc.transform(Q) @ self.Pp; M = np.stack([self.a[c] + self.b * s for c in self.cls]); df = Z[:, None] - M[None]
            d2 = np.einsum("nci,ij,ncj->nc", df, self.P, df); L = -0.5 * d2; L -= L.max(1, keepdims=True); p = np.exp(L); p /= p.sum(1, keepdims=True)
            ss = np.zeros((len(Q), len(SER))); ss[:, self.cls] = p; dd = np.full((len(Q), len(SER)), np.inf); dd[:, self.cls] = d2
            S.append(ss); D.append(dd); Y.append(np.full(len(Q), S2I[k[0]]))
        return np.concatenate(Y), np.concatenate(S), np.concatenate(D)
SPLITS = {"paper split": ([2, 14, 26, 50, 62], [38], [8, 20, 32, 44, 56]), "confirmation split": ([8, 26, 44, 62], [32], [14, 20, 38, 50, 56])}
PACKETS = [256, 512, 1024, 2048]
a58, a79 = S2I["3123D58"], S2I["3123D79"]; TWIN_OF = {a58: a79, a79: a58}; R12 = []
for sname, (gal, val, tst) in SPLITS.items():
    for n_ in PACKETS:
        for h in tqdm(SER, desc=f"{sname[:5]} | {n_}", leave=False):
            hi = S2I[h]; oc = np.arange(len(SER)) != hi; enr = [k for k in keys(gal) if k[0] != h]
            try:
                base = M10(enr, n_, False)
                Gh = [feats(k, repS, n_, max(1, n_ // 8)) for k in keys(gal) if k[0] == h]; Gh = [g for g in Gh if len(g)]
                zh = base.sc.transform(np.concatenate(Gh)).mean(0)                    # attacker's own fingerprint (labelling only)
            except ValueError: continue
            dist = {c: float((zh - base.a[c]) @ base.P @ (zh - base.a[c])) for c in base.cls}
            near = sorted(dist, key=dist.get); nn1, nn3 = near[:1], near[:3]; far_ = [c for c in base.cls if c not in nn3]
            for mname, both in [("baseline (paper)", False), ("both together", True)]:
                m = base if not both else M10(enr, n_, True)
                try: yv, Sv, Dv = m.run(val); yt, St, Dt = m.run(tst)
                except ValueError: continue
                kv = yv != hi; yv, Sv, Dv = yv[kv], Sv[kv], Dv[kv]; iv = np.arange(len(yv))
                mkv = np.ones_like(Sv, bool); mkv[iv, yv] = False; mkv[:, hi] = False; tau = thr_for_far(Sv[mkv], 0.001)
                if tau <= 0: tau = np.nextafter(0, 1)
                r = np.quantile(Dv[iv, yv], 0.99); i = np.arange(len(yt)); kn = yt != hi; mk = np.ones_like(St, bool); mk[i, yt] = False
                if not (~kn).any() or not kn.any(): continue
                for gn, A in [("no gate", St >= tau), ("gate 99 %", (St >= tau) & (Dt <= r))]:
                    Ah = A[~kn]
                    R12.append(dict(split=sname, packets=n_, gate=gn, method=mname, attacker=h, closest=SER[nn1[0]],
                                    known_GAR=A[i, yt][kn].mean() * 100, insider_FAR=A[kn][(mk & oc[None])[kn]].mean() * 100,
                                    unknown_FAR=Ah[:, oc].mean() * 100, lookalike_FAR_closest1=Ah[:, nn1].mean() * 100,
                                    lookalike_FAR_closest3=Ah[:, nn3].mean() * 100, non_lookalike_FAR=Ah[:, far_].mean() * 100,
                                    twin=Ah[:, TWIN_OF[hi]].mean() * 100 if hi in TWIN_OF else np.nan,
                                    attacker_windows=int((~kn).sum()), genuine_windows=int(kn.sum())))
E10 = pd.DataFrame(R12)
T10 = E10.groupby(["split", "packets", "gate", "method"], sort=False).agg(
    known_GAR=("known_GAR", "mean"), insider_FAR=("insider_FAR", "mean"), unknown_FAR=("unknown_FAR", "mean"),
    lookalike_closest1=("lookalike_FAR_closest1", "mean"), lookalike_closest3=("lookalike_FAR_closest3", "mean"),
    non_lookalike=("non_lookalike_FAR", "mean"), D58_D79_twins=("twin", "mean"), attacker_windows=("attacker_windows", "sum"))
print("=== E10. UNKNOWN-DEVICE ATTACK — overall, LOOK-ALIKE (claims its closest 1 / 3 registered radios) and NON-LOOK-ALIKE FAR (%) ===")
print(T10.round(2).to_string())
print("\nclosest registered radio of each unknown attacker (paper split, 512 packets):")
print(E10[(E10.split == "paper split") & (E10.packets == 512)].drop_duplicates("attacker")[["attacker", "closest"]].to_string(index=False))
E10.to_csv(os.path.join(WORK, "E10_more_packets_lookalike.csv"))
