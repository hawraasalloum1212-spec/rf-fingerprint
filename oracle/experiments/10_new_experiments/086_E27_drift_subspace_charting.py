"""E27. One decomposition, two tasks: is the drift that authentication REMOVES a location (distance) signal?

Authentication removes the k = 3 drift directions V because they follow the distance, not the radio. Device charting
uses exactly such signals to place devices. Here the coordinates of a window along V, c = V' z, are used to estimate the
transmitter-receiver distance of radios the model NEVER trained on, with a ridge regression fitted on the KNOWN radios'
enrollment distances only:
  SNR only (the obvious ranging cue)  |  drift coordinates c  |  c + SNR
  and "relative" versions: c minus the radio's own coordinates in its single 26 ft enrollment recording (new radios only)
Tested on the never-enrolled distances, development data, 256 frames. Reported: mean absolute error in feet.
PASS BAR (fixed before running): for NEW radios, c + SNR (relative) has a lower distance error than SNR alone in BOTH splits.
If it passes, the same learned decomposition gives authentication (its orthogonal complement) and coarse ranging (V).
"""
assert "MV" in globals(), "run N0 first"
from sklearn.linear_model import RidgeCV
N27 = 256; rows27 = []
for sname, (gal, val, tst) in NSPLITS.items():
    for fi, (new, strangers) in enumerate(NFOLDS):
        try:
            known_r = sorted({k[0] for k in keys(gal)} - set(new) - set(strangers))
            m = MV([k for k in keys(gal) if k[0] in known_r], N27, k_dirs=3)
            coords = lambda k: m.sc.transform(feats(k, repS, N27, max(1, N27 // 8))) @ m.V if len(feats(k, repS, N27)) else np.zeros((0, 3))
            ref = {}
            for h in known_r + list(new):
                ks = [k for k in keys([N_ENROLL_DIST], (1,)) if k[0] == h]; C = [coords(k) for k in ks]; C = [c for c in C if len(c)]
                if C: ref[h] = np.concatenate(C).mean(0)
            def table(radios, ds):
                X, Xr, s, y = [], [], [], []
                for k in keys(ds):
                    if k[0] not in radios or not np.isfinite(SNR(k)): continue
                    c = coords(k)
                    if not len(c): continue
                    X.append(c); Xr.append(c - ref.get(k[0], np.full(3, np.nan))); s.append(np.full(len(c), SNR(k))); y.append(np.full(len(c), float(k[1])))
                return np.concatenate(X), np.concatenate(Xr), np.concatenate(s)[:, None], np.concatenate(y)
            Xk, Xkr, sk, yk = table(known_r, gal); trn_ok = np.isfinite(Xkr).all(1)
            FEATS = {"SNR only": (lambda X, Xr, s: s), "drift coordinates": (lambda X, Xr, s: X), "drift coordinates + SNR": (lambda X, Xr, s: np.c_[X, s]),
                     "relative drift coordinates": (lambda X, Xr, s: Xr), "relative drift coordinates + SNR": (lambda X, Xr, s: np.c_[Xr, s])}
            for who, radios in [("new radios", list(new)), ("strangers", list(strangers))]:
                Xt, Xtr, st, yt = table(radios, tst)
                for fname, f in FEATS.items():
                    rel = fname.startswith("relative")
                    if rel and who == "strangers": continue            # strangers have no enrollment recording
                    tr = trn_ok if rel else np.ones(len(yk), bool); te = np.isfinite(Xtr).all(1) if rel else np.ones(len(yt), bool)
                    reg = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(f(Xk, Xkr, sk)[tr], yk[tr])
                    pred = reg.predict(f(Xt, Xtr, st)[te])
                    rows27.append(dict(split=sname, fold=fi, tested=who, features=fname, MAE_ft=float(np.mean(np.abs(pred - yt[te]))),
                                       baseline_MAE_ft=float(np.mean(np.abs(yk.mean() - yt[te])))))
        except Exception as e:
            print("E27", sname, fi, "skipped:", repr(e)[:120])
    print(f"E27 {sname} done")
E27 = pd.DataFrame(rows27); E27.to_csv(os.path.join(N_OUT, "E27_drift_subspace_charting.csv"), index=False)
print("\n=== E27. Distance error (ft) of radios never trained on, never-enrolled distances, development data (mean over folds) ===")
T27 = E27.groupby(["split", "tested", "features"], sort=False)[["MAE_ft", "baseline_MAE_ft"]].mean().round(2); display(T27)
print("baseline_MAE_ft = always guessing the average training distance")
m27 = lambda s, f: float(T27.loc[(s, "new radios", f), "MAE_ft"])
PASS27 = all(m27(s, "relative drift coordinates + SNR") < m27(s, "SNR only") for s in NSPLITS)
print("PASS (drift coordinates add distance information beyond SNR for new radios, both splits):", PASS27)
