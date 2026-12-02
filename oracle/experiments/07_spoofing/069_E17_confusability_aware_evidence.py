"""E17. (B) CONFUSABILITY-AWARE EVIDENCE: more packets only for claims of radios that have close look-alikes

Stage E17 of the ORACLE authentication pipeline (stage 69 of 82 in run order).
Source: notebook cell(s) 99. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== E17. (B) CONFUSABILITY-AWARE EVIDENCE: more packets only for claims of radios that have close look-alikes =====================
# Same full open set as E12 (10 known train; 4 new registered from ONE recording; 2 strangers never trained or registered).
# Two frozen systems (256 and 512 packets), each with its own threshold (0.1 % val FAR) and gate (99 % of genuine val windows),
# both set on the KNOWN radios only. Risk of a claimed radio c = distance to its nearest REGISTERED neighbour (computed from the
# registered radios' stored averages only; strangers never used). Policies:
#   uniform 256 | uniform 512 | RISK-AWARE: the riskiest third of identities get 512 packets, the rest 256
#   CONTROL: the same number of identities get 512 packets, but chosen at RANDOM (10 draws) -> is the risk ranking what helps?
assert "M10" in globals(), "run E10 (v2) first (defines M10)"
import copy, traceback
from collections import defaultdict
from tqdm import tqdm
SNR = lambda k: float(INFO[k]["snr_db"])
HAS_UNTOUCHED = "untouched" in globals() and "FF_B" in globals()
SPLITS17 = {"paper split": ([2, 14, 26, 50, 62], [38], [8, 20, 32, 44, 56]), "confirmation split": ([8, 26, 44, 62], [32], [14, 20, 38, 50, 56])}
FOLDS17 = []
for sd in range(5):
    perm = list(np.array(SER)[np.random.default_rng(100 + sd).permutation(len(SER))])          # same partitions as E12-E16
    for j in range(0, len(SER), 4):
        FOLDS17.append((perm[j:j + 4], [perm[(j + 4 + t) % len(SER)] for t in range(2)]))

def avg_fp(m, n, ks):
    G = [(feats(k, repS, n, max(1, n // 8)), k) for k in ks]; G = [(g, k) for g, k in G if len(g) and np.isfinite(SNR(k))]
    if not G: return None
    zm = np.stack([(m.sc.transform(g) @ m.Pp).mean(0) for g, _ in G]); s = np.array([SNR(k) for _, k in G])
    return zm.mean(0) - m.b * s.mean()

def build(known_keys, new, n, val):
    m = M10(known_keys, n, True)
    yv, Sv, Dv = m.run(val); kv = np.isin(yv, m.cls); yv, Sv, Dv = yv[kv], Sv[kv], Dv[kv]; iv = np.arange(len(yv))
    mkv = np.zeros_like(Sv, bool); mkv[:, m.cls] = True; mkv[iv, yv] = False
    tau = thr_for_far(Sv[mkv], 0.001); tau = tau if tau > 0 else np.nextafter(0, 1); r = np.quantile(Dv[iv, yv], 0.99)
    for h in new:
        a_ = avg_fp(m, n, [k for k in keys([26], (1,)) if k[0] == h])
        if a_ is not None: m.a[S2I[h]] = a_; m.cls = sorted(set(m.cls) | {S2I[h]})
    return m, tau, r

def acc_mat(m, tau, r, ks):
    """acceptance rate of every (sender radio, claimed radio) pair, averaged over windows"""
    out = {}
    for h in sorted({k[0] for k in ks}):
        A = []
        for k in [k for k in ks if k[0] == h]:
            Q = feats(k, repS, m.n); s = SNR(k)
            if not len(Q) or not np.isfinite(s): continue
            Z = m.sc.transform(Q) @ m.Pp; M = np.stack([m.a[c] + m.b * s for c in m.cls]); df = Z[:, None] - M[None]
            d2 = np.einsum("nci,ij,ncj->nc", df, m.P, df); L = -0.5 * d2; L -= L.max(1, keepdims=True); p = np.exp(L); p /= p.sum(1, keepdims=True)
            A.append((p >= tau) & (d2 <= r))
        if A: out[h] = dict(zip(m.cls, np.concatenate(A).mean(0)))
    return out

R17, ERRS17 = [], []
for sname, (gal, val, tst) in SPLITS17.items():
    for new, strangers in tqdm(FOLDS17, desc=sname):
        try:
            known_keys = [k for k in keys(gal) if k[0] not in set(new) | set(strangers)]
            sysm = {n: build(known_keys, new, n, val) for n in [256, 512]}
            m5 = sysm[512][0]; reg = list(m5.cls); dist = lambda u, v: float((m5.a[u] - m5.a[v]) @ m5.P @ (m5.a[u] - m5.a[v]))
            risk = {c: min(dist(c, o) for o in reg if o != c) for c in reg}; n_hi = int(np.ceil(len(reg) / 3))
            hi_graph = set(sorted(reg, key=risk.get)[:n_hi])
            closest_reg = {c: min((o for o in reg if o != c), key=lambda o: dist(c, o)) for c in reg}
            a_str = {h: avg_fp(m5, 512, [k for k in keys(gal) if k[0] == h]) for h in strangers}          # labelling only
            closest_str = {h: min(reg, key=lambda c: float((a_str[h] - m5.a[c]) @ m5.P @ (a_str[h] - m5.a[c]))) for h in strangers if a_str[h] is not None}
            rng = np.random.default_rng(len(R17))
            POL = {"uniform 256": set(), "uniform 512": set(reg), "risk-aware (look-alike ranking)": hi_graph}
            POL.update({f"control: random identities #{i}": set(rng.choice(reg, n_hi, replace=False)) for i in range(10)})
            datas = [("development", None)] + ([("UNTOUCHED", tst)] if HAS_UNTOUCHED else [])
            senders = [k for k in keys(tst) if S2I[k[0]] in reg or k[0] in strangers]
            for dname, ud in datas:
                if ud is None: AM = {n: acc_mat(*sysm[n], senders) for n in sysm}
                else:
                    with untouched(ud): AM = {n: acc_mat(*sysm[n], senders) for n in sysm}
                for pname, hi in POL.items():
                    A = lambda h, t: AM[512 if t in hi else 256].get(h, {}).get(t, np.nan)
                    gar = np.nanmean([A(SER[c], c) for c in reg]); pk = np.mean([512 if c in hi else 256 for c in reg])
                    R17.append(dict(data=dname, split=sname, policy=pname, GAR=gar * 100, mean_packets=pk,
                                    stranger_any=np.nanmean([A(h, t) for h in strangers for t in reg]) * 100,
                                    stranger_closest=np.nanmean([A(h, t) for h, t in closest_str.items()]) * 100,
                                    lookalike_insider=np.nanmean([A(SER[closest_reg[c]], c) for c in reg]) * 100,
                                    worst_pair=np.nanmax([A(h, t) for h in [SER[c] for c in reg] + list(strangers) for t in reg if S2I[h] != t]) * 100))
        except Exception as e:
            ERRS17.append((sname, tuple(new), repr(e))); traceback.print_exc(limit=1)
E17 = pd.DataFrame(R17); E17.to_csv(os.path.join(WORK, "E17_risk_aware_packets.csv"))
print(f"E17 finished: {len(E17)} rows saved, {len(ERRS17)} folds failed", ERRS17[:3])
E17["policy_group"] = E17.policy.str.replace(r" #\d+$", "", regex=True)
COLS17 = ["GAR", "mean_packets", "stranger_any", "stranger_closest", "lookalike_insider", "worst_pair"]
for dname in (["UNTOUCHED"] if HAS_UNTOUCHED else []) + ["development"]:
    T17 = E17[E17.data == dname].groupby(["split", "policy_group"], sort=False)[COLS17].mean()
    print(f"\n=== E17 [{dname}] risk-aware packets vs uniform vs RANDOM control (%; mean_packets per decision) ===")
    print(T17.round(2).to_string())
print("\nThe risk-aware policy is useful only if it beats the RANDOM control (same number of 512-packet identities) on look-alike attacks.")
