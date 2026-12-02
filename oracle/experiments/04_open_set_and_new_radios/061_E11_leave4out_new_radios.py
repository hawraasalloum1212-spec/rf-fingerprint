"""E11. LEAVE-4-RADIOS-OUT: NEW RADIOS NEVER SEEN IN TRAINING, ATTACKED BY OTHER UNSEEN RADIOS

Stage E11 of the ORACLE authentication pipeline (stage 61 of 82 in run order).
Source: notebook cell(s) 90. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== E11. LEAVE-4-RADIOS-OUT: NEW RADIOS NEVER SEEN IN TRAINING, ATTACKED BY OTHER UNSEEN RADIOS =====================
# Each fold: the system ("both together", M0) is trained on 12 radios only (scaler, covariance, distance directions, SNR slope).
# Threshold (0.1 % val FAR) and gate radius (99 % of genuine val windows) are set on the validation distance with those 12 radios only.
# Then the 4 held-out radios are enrolled by storing ONLY their average fingerprint (nothing retrained), from
#   (a) all enrolled distances, both runs   or   (b) ONE recording (26 ft, run 1).
# Tested: new radios accepted | new radio claiming another NEW radio (unseen vs unseen) | known radio claiming a new radio |
#         look-alike attack on a new radio (its closest radio claims it) | worst attacker-target pair on new radios.
# group size 1 = E1 style (one new radio at a time, 16 folds); group size 4 = 5 random partitions x 4 groups = 20 folds.
# Runs on development test data and, if Z1/Z2 were run, once on the UNTOUCHED test data (samples 8M-20M).
assert "M10" in globals(), "run E10 (v2) first (defines M10)"
import copy, traceback
from tqdm import tqdm
SNR = lambda k: float(INFO[k]["snr_db"])
HAS_UNTOUCHED = "untouched" in globals() and "FF_B" in globals()
SPLITS11 = {"paper split": ([2, 14, 26, 50, 62], [38], [8, 20, 32, 44, 56]), "confirmation split": ([8, 26, 44, 62], [32], [14, 20, 38, 50, 56])}
PACKETS11, SEEDS11 = [256, 512], range(5)
FOLDS = [("1 new radio", [[h]]) for h in SER]
for sd in SEEDS11:
    perm = list(np.array(SER)[np.random.default_rng(sd).permutation(len(SER))])
    FOLDS += [("4 new radios", [perm[j:j + 4]]) for j in range(0, len(SER), 4)]
FOLDS = [(g, grp[0]) for g, grp in FOLDS]

def add_new(m, h, n, ks):
    """enroll radio h by its average fingerprint only (scaler, directions, slope, covariance stay frozen)"""
    G = [(feats(k, repS, n, max(1, n // 8)), k) for k in ks]; G = [(g, k) for g, k in G if len(g) and np.isfinite(SNR(k))]
    if not G: return False
    zm = np.stack([(m.sc.transform(g) @ m.Pp).mean(0) for g, _ in G]); s = np.array([SNR(k) for _, k in G])
    m.a[S2I[h]] = zm.mean(0) - m.b * s.mean(); m.cls = sorted(set(m.cls) | {S2I[h]}); return True

def metrics(m, yt, St, Dt, tau, r, new):
    ni = np.array([S2I[h] for h in new]); kn_i = np.array([c for c in m.cls if c not in ni]); i = np.arange(len(yt))
    isnew = np.isin(yt, ni); out = []
    for gn, A in [("no gate", St >= tau), ("gate 99 %", (St >= tau) & (Dt <= r))]:
        g = A[i, yt]; row = dict(gate=gn, new_GAR=g[isnew].mean() * 100 if isnew.any() else np.nan,
                                 known_GAR=g[~isnew & np.isin(yt, kn_i)].mean() * 100)
        # unseen radio claiming ANOTHER unseen radio
        uu = [A[yt == a, t].mean() for a in ni for t in ni if a != t and (yt == a).any()]
        row["unseen_attacks_unseen"] = np.mean(uu) * 100 if uu else np.nan
        # known radio claiming a new radio
        row["known_attacks_new"] = A[np.isin(yt, kn_i)][:, ni].mean() * 100
        # look-alike: the radio closest to each new radio (in the frozen model) claims it
        la, wp = [], []
        for t in ni:
            d = {c: float((m.a[t] - m.a[c]) @ m.P @ (m.a[t] - m.a[c])) for c in m.cls if c != t}
            c1 = min(d, key=d.get)
            if (yt == c1).any(): la.append(A[yt == c1, t].mean())
            wp += [A[yt == a, t].mean() for a in np.unique(yt) if a != t]
        row["lookalike_attacks_new"] = np.mean(la) * 100 if la else np.nan
        row["worst_pair_on_new"] = np.max(wp) * 100 if wp else np.nan
        out.append(row)
    return out

R11, ERRS11 = [], []
for sname, (gal, val, tst) in SPLITS11.items():
    for n_ in PACKETS11:
        for gsize, new in tqdm(FOLDS, desc=f"{sname[:5]} | {n_}"):
            try:
                base = M10([k for k in keys(gal) if k[0] not in new], n_, True)
                yv, Sv, Dv = base.run(val); kv = np.isin(yv, base.cls); yv, Sv, Dv = yv[kv], Sv[kv], Dv[kv]; iv = np.arange(len(yv))
                mkv = np.zeros_like(Sv, bool); mkv[:, base.cls] = True; mkv[iv, yv] = False
                tau = thr_for_far(Sv[mkv], 0.001); tau = tau if tau > 0 else np.nextafter(0, 1); r = np.quantile(Dv[iv, yv], 0.99)
                for ename, pick in [("all enrolled distances", lambda h: [k for k in keys(gal) if k[0] == h]),
                                    ("one recording (26 ft, run 1)", lambda h: [k for k in keys([26], (1,)) if k[0] == h])]:
                    m = copy.deepcopy(base); ok = [h for h in new if add_new(m, h, n_, pick(h))]
                    if not ok: continue
                    datas = [("development", None)] + ([("UNTOUCHED", tst)] if HAS_UNTOUCHED else [])
                    for dname, ud in datas:
                        if ud is None: yt, St, Dt = m.run(tst)
                        else:
                            with untouched(ud): yt, St, Dt = m.run(tst)
                        for row in metrics(m, yt, St, Dt, tau, r, ok):
                            R11.append(dict(data=dname, split=sname, packets=n_, group=gsize, enrollment=ename, new=",".join(ok), **row))
            except Exception as e:
                ERRS11.append((sname, n_, gsize, tuple(new), repr(e))); traceback.print_exc(limit=1)
E11 = pd.DataFrame(R11); E11.to_csv(os.path.join(WORK, "E11_leave4out_new_radios.csv"))
print(f"E11 finished: {len(E11)} rows saved, {len(ERRS11)} folds failed", ERRS11[:3])
COLS = ["new_GAR", "known_GAR", "unseen_attacks_unseen", "known_attacks_new", "lookalike_attacks_new", "worst_pair_on_new"]
for gn in ["gate 99 %", "no gate"]:
    T11 = E11[E11.gate == gn].groupby(["data", "split", "packets", "group", "enrollment"], sort=False)[COLS].mean()
    print(f"\n=== E11. NEW RADIOS NEVER IN TRAINING — {gn}, 0.1 % val FAR, averaged over folds (%) ===")
    print(T11.round(2).to_string())
print("\ncheck: '1 new radio' rows are the E1 setting with the final system; '4 new radios' is the harder, open-set setting.")
