"""E13. SPOOFING: STRANGERS WHO COPY THE TARGET'S HARDWARE TRAITS

Stage E13 of the ORACLE authentication pipeline (stage 65 of 82 in run order).
Source: notebook cell(s) 95. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== E13. SPOOFING: STRANGERS WHO COPY THE TARGET'S HARDWARE TRAITS =====================
# Same full open set as E12: 10 KNOWN radios train the system ("both together", M0, threshold 0.1 % val FAR + gate 99 %, from
# validation with the known radios only); 4 NEW radios are registered from ONE recording (26 ft, run 1); 2 STRANGERS are never trained
# and never registered. Now each stranger SPOOFS: before transmitting, it shifts some of its traits toward the target's values.
# The attacker learns the target's values by eavesdropping on the target's enrollment-distance signals, and its own values from its own
# enrollment-distance signals (the system never uses either). Spoof = shift each chosen trait by (target mean - own mean) * alpha.
# Because a window fingerprint is the AVERAGE of packet traits, shifting every packet = shifting the window by the same amount, so the
# spoof is applied to the stranger's real test windows (test distances, never enrolled). The attacker keeps its own noise.
# Levels: L0 no spoof | L1 fake CFO | L1b fake IQ + LO only | L2 fake CFO + IQ + LO | L3 copy ALL 11 traits, alpha = 0.25 / 0.5 / 0.75 / 1
# NOTE: feature-level simulation (a real attacker applies it before the channel); for CFO this is essentially exact.
assert "M10" in globals(), "run E10 (v2) first (defines M10)"
import copy, traceback
from tqdm import tqdm
SNR = lambda k: float(INFO[k]["snr_db"])
HAS_UNTOUCHED = "untouched" in globals() and "FF_B" in globals()
fs_, sl_ = REPS[repS]; assert fs_ == "cf2", REPS[repS]
NAMES = list(CF2_NAMES) if sl_ is None else list(np.array(CF2_NAMES)[sl_])
COL_CFO = [j for j, nm in enumerate(NAMES) if nm.startswith("cfo")]
COL_IQLO = [j for j, nm in enumerate(NAMES) if nm.startswith("iq") or nm.startswith("lo_")]
COL_ALL = list(range(len(NAMES)))
print("traits:", NAMES, "\n  CFO:", [NAMES[j] for j in COL_CFO], "| IQ + LO:", [NAMES[j] for j in COL_IQLO])
LEVELS = [("L0 no spoof", [], 0.0), ("L1 fake CFO", COL_CFO, 1.0), ("L1b fake IQ + LO only", COL_IQLO, 1.0),
          ("L2 fake CFO + IQ + LO", COL_CFO + COL_IQLO, 1.0)] + [(f"L3 copy all traits, alpha {a:g}", COL_ALL, a) for a in [0.25, 0.5, 0.75, 1.0]]
SPLITS13 = {"paper split": ([2, 14, 26, 50, 62], [38], [8, 20, 32, 44, 56]), "confirmation split": ([8, 26, 44, 62], [32], [14, 20, 38, 50, 56])}
PACKETS13 = [256, 512]
FOLDS13 = []
for sd in range(5):
    perm = list(np.array(SER)[np.random.default_rng(100 + sd).permutation(len(SER))])          # same partitions as E12
    for j in range(0, len(SER), 4):
        FOLDS13.append((perm[j:j + 4], [perm[(j + 4 + t) % len(SER)] for t in range(2)]))

def raw_mean(h, gal):
    """a radio's average raw trait values from its enrollment-distance recordings (what an eavesdropper can measure)"""
    A = [FF[k][fs_].astype(np.float64) for k in keys(gal) if k[0] == h and len(FF[k][fs_])]
    A = [a if sl_ is None else a[:, sl_] for a in A]
    return np.mean([a.mean(0) for a in A], 0) if A else None

def avg_fp(m, n, ks):
    G = [(feats(k, repS, n, max(1, n // 8)), k) for k in ks]; G = [(g, k) for g, k in G if len(g) and np.isfinite(SNR(k))]
    if not G: return None
    zm = np.stack([(m.sc.transform(g) @ m.Pp).mean(0) for g, _ in G]); s = np.array([SNR(k) for _, k in G])
    return zm.mean(0) - m.b * s.mean()

def claim(m, Q, s, t, tau, r):
    """the frozen system's decision when windows Q (signal SNR s) claim radio t: (no gate, gate 99 %)"""
    Z = m.sc.transform(Q) @ m.Pp; M = np.stack([m.a[c] + m.b * s for c in m.cls]); df = Z[:, None] - M[None]
    d2 = np.einsum("nci,ij,ncj->nc", df, m.P, df); L = -0.5 * d2; L -= L.max(1, keepdims=True); p = np.exp(L); p /= p.sum(1, keepdims=True)
    j = m.cls.index(t); a_ = p[:, j] >= tau; return a_, a_ & (d2[:, j] <= r)

R13, ERRS13 = [], []
for sname, (gal, val, tst) in SPLITS13.items():
    for n_ in PACKETS13:
        for new, strangers in tqdm(FOLDS13, desc=f"{sname[:5]} | {n_}"):
            try:
                base = M10([k for k in keys(gal) if k[0] not in set(new) | set(strangers)], n_, True)
                yv, Sv, Dv = base.run(val); kv = np.isin(yv, base.cls); yv, Sv, Dv = yv[kv], Sv[kv], Dv[kv]; iv = np.arange(len(yv))
                mkv = np.zeros_like(Sv, bool); mkv[:, base.cls] = True; mkv[iv, yv] = False
                tau = thr_for_far(Sv[mkv], 0.001); tau = tau if tau > 0 else np.nextafter(0, 1); r = np.quantile(Dv[iv, yv], 0.99)
                m = copy.deepcopy(base)
                for h in new:
                    a_ = avg_fp(m, n_, [k for k in keys([26], (1,)) if k[0] == h])
                    if a_ is not None: m.a[S2I[h]] = a_; m.cls = sorted(set(m.cls) | {S2I[h]})
                reg = list(m.cls); MU = {c: raw_mean(SER[c], gal) for c in reg}
                datas = [("development", None)] + ([("UNTOUCHED", tst)] if HAS_UNTOUCHED else [])
                for h in strangers:
                    mu_h = raw_mean(h, gal); a_h = avg_fp(m, n_, [k for k in keys(gal) if k[0] == h])
                    if mu_h is None or a_h is None: continue
                    closest = min(reg, key=lambda c: float((a_h - m.a[c]) @ m.P @ (a_h - m.a[c])))   # labelling only
                    for dname, ud in datas:
                        def windows():
                            W = []
                            for k in [k for k in keys(tst) if k[0] == h]:
                                Q = feats(k, repS, n_); s = SNR(k)
                                if len(Q) and np.isfinite(s): W.append((Q, s))
                            return W
                        if ud is None: W = windows()
                        else:
                            with untouched(ud): W = windows()
                        if not W: continue
                        for lname, cols, alpha in LEVELS:
                            for t in reg:
                                if MU[t] is None: continue
                                delta = np.zeros(len(NAMES)); delta[cols] = alpha * (MU[t] - mu_h)[cols]
                                res = [claim(m, Q + delta, s, t, tau, r) for Q, s in W]
                                ng = np.concatenate([x[0] for x in res]).mean() * 100; gt = np.concatenate([x[1] for x in res]).mean() * 100
                                for gn, v in [("no gate", ng), ("gate 99 %", gt)]:
                                    R13.append(dict(data=dname, split=sname, packets=n_, gate=gn, level=lname, stranger=h, target=SER[t],
                                                    target_type="new" if SER[t] in new else "known", closest=(t == closest), accepted=v))
            except Exception as e:
                ERRS13.append((sname, n_, tuple(new), repr(e))); traceback.print_exc(limit=1)
E13 = pd.DataFrame(R13); E13.to_csv(os.path.join(WORK, "E13_spoofing.csv"))
print(f"E13 finished: {len(E13)} rows saved, {len(ERRS13)} folds failed", ERRS13[:3])
order = [l for l, _, _ in LEVELS]
def summary(d):
    pair = d.groupby(["stranger", "target"]).accepted.mean()
    return pd.Series(dict(any_target=d.accepted.mean(), new_targets=d[d.target_type == "new"].accepted.mean(),
                          closest_target=d[d.closest].accepted.mean(), worst_pair=pair.max()))
for dname in (["UNTOUCHED"] if HAS_UNTOUCHED else []) + ["development"]:
    for gn in ["gate 99 %", "no gate"]:
        d = E13[(E13.data == dname) & (E13.gate == gn)]
        T13 = d.groupby(["split", "packets", "level"], sort=False).apply(summary).unstack("level")
        print(f"\n=== E13 [{dname} | {gn}] stranger SPOOF acceptance (%) per attempt — averaged over 20 folds x 2 strangers ===")
        for col in ["any_target", "closest_target", "new_targets", "worst_pair"]:
            print(f"\n-- {col} --"); print(T13[col][order].round(2).to_string())
print("\nany_target: stranger claims a registered radio (average over all) | closest_target: claims the radio most like itself |"
      "\nnew_targets: claims a NEW radio (never trained) | worst_pair: the single easiest stranger-target pair")
