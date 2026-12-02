"""H1. THE COMBINED PIPELINE (+ "multi-agent" vote) WITH A FULL ABLATION

Stage H1 of the ORACLE authentication pipeline (stage 56 of 82 in run order).
Source: notebook cell(s) 85. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== H1. THE COMBINED PIPELINE (+ "multi-agent" vote) WITH A FULL ABLATION =====================
# One system, built from the pieces that worked, every stage switchable so its contribution is measured:
#   S1  global check      : "both together" claim probability >= θ (0.1 % val FAR) and inside the 99 % pooled gate
#   S2  graph verifier    : claimed radio checked against its 3 confusability-graph neighbours (G1), radius 99 %
#   AD  adaptive packets  : decide at 256 packets when clearly sure (S1 10x stricter + inside 90 % of both radii) or clearly out
#                           (beyond 99.9 % gate); otherwise listen to all 512 (F3)
#   VOTE ("multi-agent")  : after S1, three independent verifiers vote — graph verifier (G1), identity gate (F1), UBM likelihood
#                           ratio (F4 LR-2); accept on a 2-of-3 majority
#   STEP-UP (decision)    : a genuine claim that is not accepted but is still plausible (prob >= θ and inside the 99.99 % gate)
#                           is asked for a second factor instead of being rejected -> "direct GAR" and "GAR incl. step-up"
# Everything from enrollment / validation only; unknown attacker excluded; same 512-packet windows for every system; both splits.
assert all(v in globals() for v in ["M10", "M11", "Stage2", "LRModel", "m_score"]), "run E10 (v2), F1, F3, F4 and G1 first"
def s2_rows(s2, m, Q, SNv):
    """graph-verifier distance for given window features (rows) and their SNR"""
    D = np.full((len(Q), len(SER)), np.inf); u = m.sc.transform(Q) @ m.Pp - m.b * SNv[:, None]
    for c in m.cls: v = (u - m.a[c]) @ s2.W[c]; D[:, c] = np.einsum("ni,ij,nj->n", v, s2.Pv[c], v)
    return D
def score_rows_(m, Q, SNv):
    out = [m_score(m, Q[j:j + 1], SNv[j]) for j in range(len(Q))]; return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])
def windows512(ds):
    Y, Q1, Q2, SN = [], [], [], []
    for k in keys(ds):
        q2 = feats(k, repS, 512); s = SNR(k)
        if not len(q2) or not np.isfinite(s): continue
        Y.append(np.full(len(q2), S2I[k[0]])); Q1.append(feats(k, repS, 256, 512)[:len(q2)]); Q2.append(q2); SN.append(np.full(len(q2), s))
    return np.concatenate(Y), np.concatenate(Q1), np.concatenate(Q2), np.concatenate(SN)
def thr_claims(y, S, hi, far):
    i = np.arange(len(y)); mk = np.isfinite(S); mk[i, y] = False; mk[:, hi] = False; t = thr_for_far(S[mk], far)
    return np.nextafter(0, 1) if t <= 0 else t
SPLITS = {"paper split": ([2, 14, 26, 50, 62], [38], [8, 20, 32, 44, 56]), "confirmation split": ([8, 26, 44, 62], [32], [14, 20, 38, 50, 56])}
a58, a79 = S2I["3123D58"], S2I["3123D79"]; TWIN_OF = {a58: a79, a79: a58}; RH, ERRH = [], []
import traceback
def h1_round(sname, gal, val, tst, h):
    hi = S2I[h]; oc = np.arange(len(SER)) != hi; enr = [k for k in keys(gal) if k[0] != h]
    ref = M10(enr, 512, False); Gh = [g for g in (feats(k, repS, 512, 64) for k in keys(gal) if k[0] == h) if len(g)]
    zh = ref.sc.transform(np.concatenate(Gh)).mean(0); dist = {c: float((zh - ref.a[c]) @ ref.P @ (zh - ref.a[c])) for c in ref.cls}; nn1 = min(dist, key=dist.get)
    m2, m1 = M10(enr, 512, True), M10(enr, 256, True); g2, g1 = Stage2(m2, enr), Stage2(m1, enr)
    idg = M11(enr, 512, True, 0.5); lr = LRModel(enr, 512)
    yv, Q1v, Q2v, SNv = windows512(val); yt, Q1t, Q2t, SNt = windows512(tst); kv = yv != hi
    yv, Q1v, Q2v, SNv = yv[kv], Q1v[kv], Q2v[kv], SNv[kv]; iv = np.arange(len(yv)); kn = yt != hi; i = np.arange(len(yt))
    if not (~kn).any() or not kn.any(): raise RuntimeError("no attacker or no genuine test windows")
    # ---- scores on validation and test (same 512 windows; S1 at 256 uses the first half) ----
    Sv2, Dv2 = score_rows_(m2, Q2v, SNv); St2, Dt2 = score_rows_(m2, Q2t, SNt); Sv1, Dv1 = score_rows_(m1, Q1v, SNv); St1, Dt1 = score_rows_(m1, Q1t, SNt)
    Gv2, Gt2 = s2_rows(g2, m2, Q2v, SNv), s2_rows(g2, m2, Q2t, SNt); Gv1, Gt1 = s2_rows(g1, m1, Q1v, SNv), s2_rows(g1, m1, Q1t, SNt)
    _, _, Iv, _ = idg.run(val); _, _, It, _ = idg.run(tst); Iv = Iv[kv]
    _, Lv, _ = lr.run(val); _, Lt, _ = lr.run(tst); Lv2 = Lv["LR-2"][kv]; Lt2 = Lt["LR-2"]
    if not (len(Iv) == len(yv) and len(It) == len(yt) and len(Lt2) == len(yt)): raise RuntimeError("window mismatch between models")
    own = lambda D, y: D[np.arange(len(y)), y]
    t2, t1, t1s = thr_claims(yv, Sv2, hi, 0.001), thr_claims(yv, Sv1, hi, 0.001), thr_claims(yv, Sv1, hi, 0.0001); tL = thr_claims(yv, Lv2, hi, 0.001)
    r2, r2loose, r1_99, r1_90, r1_999 = np.quantile(own(Dv2, yv), 0.99), np.quantile(own(Dv2, yv), 0.9999), np.quantile(own(Dv1, yv), 0.99), np.quantile(own(Dv1, yv), 0.90), np.quantile(own(Dv1, yv), 0.999)
    q2, q2_90, q1_90 = np.quantile(own(Gv2, yv), 0.99), np.quantile(own(Gv2, yv), 0.90), np.quantile(own(Gv1, yv), 0.90); qi = np.quantile(own(Iv, yv), 0.99)
    S1_512 = (St2 >= t2) & (Dt2 <= r2); S2_512 = Gt2 <= q2
    early_acc = (St1 >= t1s) & (Dt1 <= r1_90) & (Gt1 <= q1_90); early_rej = Dt1 > r1_999
    vote = (S2_512.astype(int) + (It <= qi).astype(int) + (Lt2 >= tL).astype(int)) >= 2
    plaus = (St2 >= t2) & (Dt2 <= r2loose)
    SYS = {"S1 only (current system)": (S1_512, None), "S1 + S2 graph verifier": (S1_512 & S2_512, None),
           "S1 + S2 + adaptive packets (full pipeline)": (early_acc | (~early_acc & ~early_rej & S1_512 & S2_512), np.where(early_acc | early_rej, 256, 512)),
           "S1 + adaptive packets (no S2)": ((St1 >= t1s) & (Dt1 <= r1_90) | (~((St1 >= t1s) & (Dt1 <= r1_90)) & ~early_rej & S1_512),
                                            np.where(((St1 >= t1s) & (Dt1 <= r1_90)) | early_rej, 256, 512)),
           "S1 + multi-agent vote (2 of 3)": (S1_512 & vote, None)}
    out = []
    for nm, (A, U) in SYS.items():
        U = np.full(A.shape, 512) if U is None else U; Ah = A[~kn]; mk = (np.arange(len(SER))[None] != yt[kn][:, None]) & oc[None]
        out.append(dict(split=sname, system=nm, attacker=h, direct_GAR=A[i, yt][kn].mean() * 100, GAR_with_stepup=(A | plaus)[i, yt][kn].mean() * 100,
                        insider_FAR=A[kn][mk].mean() * 100, unknown_FAR=Ah[:, oc].mean() * 100, lookalike_closest1=Ah[:, nn1].mean() * 100,
                        twin=Ah[:, TWIN_OF[hi]].mean() * 100 if hi in TWIN_OF else np.nan, packets_genuine=U[i, yt][kn].mean(), packets_attacker=U[~kn][:, oc].mean()))
    return out
for sname, (gal, val, tst) in SPLITS.items():
    for h in tqdm(SER, desc=f"H1 {sname[:5]}"):
        try: RH += h1_round(sname, gal, val, tst, h)
        except Exception: ERRH.append(f"{sname} | {h} | " + traceback.format_exc()[-600:])
H1 = pd.DataFrame(RH); H1.to_csv(os.path.join(WORK, "H1_pipeline.csv"), index=False)
print(f"H1 finished: {len(RH)} rows saved, {len(ERRH)} rounds failed" + ("" if not ERRH else "\nFIRST ERROR:\n" + ERRH[0]))
print("\n=== H1. COMBINED PIPELINE + ABLATION — 512-packet windows, averaged over 16 unknown attackers (%; packets = average listened) ===")
print(H1.groupby(["split", "system"], sort=False).mean(numeric_only=True).round(2).to_string())
print("-> each row adds or removes ONE component, so the difference between rows is that component's contribution.")
print("-> 'GAR_with_stepup' = genuine devices that get in directly OR are asked for a second factor (not rejected).")
