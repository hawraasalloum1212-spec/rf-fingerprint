"""F3. SEQUENTIAL (ADAPTIVE) AUTHENTICATION: decide at 256 packets when sure, listen to 512 only when unsure

Stage F3 of the ORACLE authentication pipeline (stage 51 of 82 in run order).
Source: notebook cell(s) 67. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== F3. SEQUENTIAL (ADAPTIVE) AUTHENTICATION: decide at 256 packets when sure, listen to 512 only when unsure =====================
# Same 512-packet windows for every system, so the comparison is exact:
#   fixed 256  : decide on the FIRST 256 packets of the window (normal rule: 0.1 % val FAR threshold + 99 % gate)
#   fixed 512  : decide on all 512 packets (normal rule)
#   adaptive   : after 256 packets -> ACCEPT early only if very sure (score above a 10x stricter threshold AND inside the 90 % gate),
#                REJECT early only if clearly outside (beyond the 99.9 % gate); otherwise listen to all 512 and use the normal rule.
# Model = "both together" (E9/E10); every threshold from validation only; rules fixed in advance.
assert "M10" in globals(), "run E10 (v2) first"
def m_score(m, Q, s):
    Z = m.sc.transform(Q) @ m.Pp; M = np.stack([m.a[c] + m.b * s for c in m.cls]); df = Z[:, None] - M[None]
    d2 = np.einsum("nci,ij,ncj->nc", df, m.P, df); L = -0.5 * d2; L -= L.max(1, keepdims=True); p = np.exp(L); p /= p.sum(1, keepdims=True)
    S = np.zeros((len(Q), len(SER))); S[:, m.cls] = p; D = np.full((len(Q), len(SER)), np.inf); D[:, m.cls] = d2; return S, D
def paired_windows(ds):
    """for every 512-packet window: features of its first 256 packets and of all 512"""
    Y, Q1, Q2, SN = [], [], [], []
    for k in keys(ds):
        q2 = feats(k, repS, 512); s = SNR(k)
        if not len(q2) or not np.isfinite(s): continue
        q1 = feats(k, repS, 256, 512)[:len(q2)]; Y.append(np.full(len(q2), S2I[k[0]])); Q1.append(q1); Q2.append(q2); SN.append(np.full(len(q2), s))
    return np.concatenate(Y), np.concatenate(Q1), np.concatenate(Q2), np.concatenate(SN)
def score_rows(m, Q, SNv):
    S, D = zip(*[m_score(m, Q[j:j + 1], SNv[j]) for j in range(len(Q))]); return np.concatenate(S), np.concatenate(D)
def val_rules(m, val, hi, far):
    yv, Sv, Dv = m.run(val); kv = yv != hi; yv, Sv, Dv = yv[kv], Sv[kv], Dv[kv]; iv = np.arange(len(yv))
    mk = np.ones_like(Sv, bool); mk[iv, yv] = False; mk[:, hi] = False; t = thr_for_far(Sv[mk], far)
    return (np.nextafter(0, 1) if t <= 0 else t), Dv[iv, yv]
SPLITS = {"paper split": ([2, 14, 26, 50, 62], [38], [8, 20, 32, 44, 56]), "confirmation split": ([8, 26, 44, 62], [32], [14, 20, 38, 50, 56])}
a58, a79 = S2I["3123D58"], S2I["3123D79"]; TWIN_OF = {a58: a79, a79: a58}; R3_ = []
for sname, (gal, val, tst) in SPLITS.items():
    for h in tqdm(SER, desc=f"F3 {sname[:5]}", leave=False):
        hi = S2I[h]; oc = np.arange(len(SER)) != hi; enr = [k for k in keys(gal) if k[0] != h]
        try:
            ref = M10(enr, 512, False); Gh = [g for g in (feats(k, repS, 512, 64) for k in keys(gal) if k[0] == h) if len(g)]
            zh = ref.sc.transform(np.concatenate(Gh)).mean(0); m1, m2 = M10(enr, 256, True), M10(enr, 512, True)
            t1, own1 = val_rules(m1, val, hi, 0.001); t1s, _ = val_rules(m1, val, hi, 0.0001); t2, own2 = val_rules(m2, val, hi, 0.001)
            yt, Q1, Q2, SNt = paired_windows(tst)
        except ValueError: continue
        dist = {c: float((zh - ref.a[c]) @ ref.P @ (zh - ref.a[c])) for c in ref.cls}; nn1 = min(dist, key=dist.get)            # labelling only
        S1, D1 = score_rows(m1, Q1, SNt); S2, D2 = score_rows(m2, Q2, SNt); kn = yt != hi; i = np.arange(len(yt))
        if not (~kn).any() or not kn.any(): continue
        A256 = (S1 >= t1) & (D1 <= np.quantile(own1, 0.99)); A512 = (S2 >= t2) & (D2 <= np.quantile(own2, 0.99))
        early_acc = (S1 >= t1s) & (D1 <= np.quantile(own1, 0.90)); early_rej = D1 > np.quantile(own1, 0.999)
        Aad = early_acc | (~early_acc & ~early_rej & A512); used = np.where(early_acc | early_rej, 256, 512)
        for nm, A, U in [("fixed 256", A256, np.full(A256.shape, 256)), ("fixed 512", A512, np.full(A512.shape, 512)), ("adaptive 256 -> 512", Aad, used)]:
            Ah = A[~kn]
            R3_.append(dict(split=sname, system=nm, attacker=h, known_GAR=A[i, yt][kn].mean() * 100, unknown_FAR=Ah[:, oc].mean() * 100,
                            lookalike_closest1=Ah[:, nn1].mean() * 100, twin=Ah[:, TWIN_OF[hi]].mean() * 100 if hi in TWIN_OF else np.nan,
                            packets_genuine=U[i, yt][kn].mean(), packets_attacker=U[~kn][:, oc].mean(),
                            decided_early_genuine=(U[i, yt][kn] == 256).mean() * 100 if nm.startswith("adaptive") else np.nan))
F3 = pd.DataFrame(R3_)
print("=== F3. SEQUENTIAL AUTHENTICATION — 'both together', same 512-packet windows, averaged over 16 unknown attackers (%; packets = average listened) ===")
print(F3.groupby(["split", "system"], sort=False).mean(numeric_only=True).round(2).to_string())
print("-> adaptive is useful if its unknown / look-alike / twin FAR is close to 'fixed 512' while its average packets are clearly below 512.")
print("check: 'fixed 512' must equal E10 (v2) 'both together | 512 | gate 99 %' (paper split: 87.29 / 0.33)")
F3.to_csv(os.path.join(WORK, "F3_sequential.csv"))
