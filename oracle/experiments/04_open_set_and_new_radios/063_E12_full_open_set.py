"""E12. FULL OPEN SET: KNOWN radios + NEW radios (never trained) + STRANGERS (never trained, never registered)

Stage E12 of the ORACLE authentication pipeline (stage 63 of 82 in run order).
Source: notebook cell(s) 92. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== E12. FULL OPEN SET: KNOWN radios + NEW radios (never trained) + STRANGERS (never trained, never registered) =====================
# Each fold (random partition of the 16 radios): 10 KNOWN radios train the system ("both together", M0) and set the threshold
# (0.1 % val FAR) and gate radius (99 % of genuine val windows). 4 NEW radios are registered by storing only their average fingerprint
# (all enrolled distances, or one recording at 26 ft run 1). 2 STRANGERS are never trained and never registered: pure outside attackers.
# Every test signal comes from the TEST distances (never enrolled). Attacks reported:
#   insider:  known -> new,  new -> new (unseen pretending to be unseen),  look-alike -> new
#   outsider: stranger -> new,  stranger -> known,  stranger -> its CLOSEST registered radio (look-alike stranger, the hardest case)
# The stranger's closest registered radio is found from the stranger's enrollment recordings, ONLY to label the attack (never used by the system).
assert "M10" in globals(), "run E10 (v2) first (defines M10)"
import copy, traceback
from tqdm import tqdm
SNR = lambda k: float(INFO[k]["snr_db"])
HAS_UNTOUCHED = "untouched" in globals() and "FF_B" in globals()
SPLITS12 = {"paper split": ([2, 14, 26, 50, 62], [38], [8, 20, 32, 44, 56]), "confirmation split": ([8, 26, 44, 62], [32], [14, 20, 38, 50, 56])}
PACKETS12, SEEDS12, N_NEW, N_STR = [256, 512], range(5), 4, 2
FOLDS12 = []
for sd in SEEDS12:
    perm = list(np.array(SER)[np.random.default_rng(100 + sd).permutation(len(SER))])
    for j in range(0, len(SER), N_NEW):
        new = perm[j:j + N_NEW]; strangers = [perm[(j + N_NEW + t) % len(SER)] for t in range(N_STR)]
        FOLDS12.append((new, strangers))

def avg_fp(m, n, ks):
    """average fingerprint of a radio in the frozen model (SNR-adjusted reference point a_c)"""
    G = [(feats(k, repS, n, max(1, n // 8)), k) for k in ks]; G = [(g, k) for g, k in G if len(g) and np.isfinite(SNR(k))]
    if not G: return None
    zm = np.stack([(m.sc.transform(g) @ m.Pp).mean(0) for g, _ in G]); s = np.array([SNR(k) for _, k in G])
    return zm.mean(0) - m.b * s.mean()

def acc(A, yt, a, t):
    w = yt == a; return A[w, t].mean() if w.any() else np.nan

R12_, ERRS12 = [], []
for sname, (gal, val, tst) in SPLITS12.items():
    for n_ in PACKETS12:
        for new, strangers in tqdm(FOLDS12, desc=f"{sname[:5]} | {n_}"):
            try:
                out_ = set(new) | set(strangers)
                base = M10([k for k in keys(gal) if k[0] not in out_], n_, True)
                yv, Sv, Dv = base.run(val); kv = np.isin(yv, base.cls); yv, Sv, Dv = yv[kv], Sv[kv], Dv[kv]; iv = np.arange(len(yv))
                mkv = np.zeros_like(Sv, bool); mkv[:, base.cls] = True; mkv[iv, yv] = False
                tau = thr_for_far(Sv[mkv], 0.001); tau = tau if tau > 0 else np.nextafter(0, 1); r = np.quantile(Dv[iv, yv], 0.99)
                for ename, pick in [("all enrolled distances", lambda h: [k for k in keys(gal) if k[0] == h]),
                                    ("one recording (26 ft, run 1)", lambda h: [k for k in keys([26], (1,)) if k[0] == h])]:
                    m = copy.deepcopy(base); okn = []
                    for h in new:
                        a_ = avg_fp(m, n_, pick(h))
                        if a_ is not None: m.a[S2I[h]] = a_; okn.append(h)
                    if not okn: continue
                    m.cls = sorted(set(m.cls) | {S2I[h] for h in okn})
                    ni = [S2I[h] for h in okn]; si = [S2I[h] for h in strangers]; ki = [c for c in m.cls if c not in ni]
                    # labelling only: each new radio's closest registered radio, each stranger's closest registered radio
                    dist = lambda u, v: float((u - v) @ m.P @ (u - v))
                    la_new = {t: min((c for c in m.cls if c != t), key=lambda c: dist(m.a[t], m.a[c])) for t in ni}
                    la_str = {}
                    for h in strangers:
                        a_ = avg_fp(m, n_, [k for k in keys(gal) if k[0] == h])
                        if a_ is not None: la_str[S2I[h]] = min(m.cls, key=lambda c: dist(a_, m.a[c]))
                    datas = [("development", None)] + ([("UNTOUCHED", tst)] if HAS_UNTOUCHED else [])
                    for dname, ud in datas:
                        if ud is None: yt, St, Dt = m.run(tst)
                        else:
                            with untouched(ud): yt, St, Dt = m.run(tst)
                        i = np.arange(len(yt))
                        for gn, A in [("no gate", St >= tau), ("gate 99 %", (St >= tau) & (Dt <= r))]:
                            g = A[i, yt]; nm_ = lambda L: np.nanmean(L) * 100 if len(L) and not np.all(np.isnan(L)) else np.nan
                            R12_.append(dict(data=dname, split=sname, packets=n_, enrollment=ename, gate=gn,
                                new_GAR=g[np.isin(yt, ni)].mean() * 100, known_GAR=g[np.isin(yt, ki)].mean() * 100,
                                known_attacks_new=nm_([acc(A, yt, a, t) for a in ki for t in ni]),
                                new_attacks_new=nm_([acc(A, yt, a, t) for a in ni for t in ni if a != t]),
                                lookalike_attacks_new=nm_([acc(A, yt, la_new[t], t) for t in ni]),
                                stranger_attacks_new=nm_([acc(A, yt, a, t) for a in si for t in ni]),
                                stranger_attacks_known=nm_([acc(A, yt, a, t) for a in si for t in ki]),
                                stranger_lookalike=nm_([acc(A, yt, a, t) for a, t in la_str.items()]),
                                stranger_worst_target=np.nanmax([acc(A, yt, a, t) for a in si for t in m.cls]) * 100))
            except Exception as e:
                ERRS12.append((sname, n_, tuple(new), repr(e))); traceback.print_exc(limit=1)
E12 = pd.DataFrame(R12_); E12.to_csv(os.path.join(WORK, "E12_full_open_set.csv"))
print(f"E12 finished: {len(E12)} rows saved, {len(ERRS12)} folds failed", ERRS12[:3])
INS = ["new_GAR", "known_GAR", "known_attacks_new", "new_attacks_new", "lookalike_attacks_new"]
OUT = ["stranger_attacks_new", "stranger_attacks_known", "stranger_lookalike", "stranger_worst_target"]
for gn in ["gate 99 %", "no gate"]:
    G12 = E12[E12.gate == gn].groupby(["data", "split", "packets", "enrollment"], sort=False)
    print(f"\n=== E12 [{gn}] GENUINE + INSIDER ATTACKS (%) — 10 known, 4 new (never trained), averaged over 20 folds ===")
    print(G12[INS].mean().round(2).to_string())
    print(f"\n=== E12 [{gn}] OUTSIDER ATTACKS: 2 strangers (never trained, never registered) (%) ===")
    print(G12[OUT].mean().round(2).to_string())
