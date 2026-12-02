"""H2. SESSION LEVEL: "security proxy" (attempt budget / lockout) + "durable agent" (continuous re-authentication)

Stage H2 of the ORACLE authentication pipeline (stage 57 of 82 in run order).
Source: notebook cell(s) 86. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== H2. SESSION LEVEL: "security proxy" (attempt budget / lockout) + "durable agent" (continuous re-authentication) =====================
# The fingerprint gives a decision per 256-packet window. A deployed gateway sees SEQUENCES of windows, so two system-level rules:
#   SECURITY PROXY  : an attacker may try N times before lockout -> P(breach within N attempts); a genuine device is locked out only
#                     after N consecutive failures -> P(lockout). N = 1, 3, 5, 10. Attacker = unknown radio claiming its CLOSEST identity.
#   DURABLE SESSION : a session is opened only if 2 of the first 3 windows pass, and stays open while 2 of the last 3 windows pass
#                     -> attacker session-open rate (look-alike claim) and genuine session drop rate per window.
# Windows are taken in time order inside each recording (recordings of the same radio concatenated). Systems: S1 only vs S1 + S2 graph.
assert all(v in globals() for v in ["M10", "Stage2", "m_score", "s2_rows", "score_rows_"]), "run E10 (v2), F3, G1 and H1 first"
def seq_decisions(m, s2, ds, rad, use_s2):
    """per radio: list of (window decisions matrix (n,16)) in time order"""
    t, r1, q2 = rad; out = {}
    for k in keys(ds):
        Q = feats(k, repS, m.n); s = SNR(k)
        if not len(Q) or not np.isfinite(s): continue
        S, D = score_rows_(m, Q, np.full(len(Q), s)); A = (S >= t) & (D <= r1)
        if use_s2: A &= s2_rows(s2, m, Q, np.full(len(Q), s)) <= q2
        out.setdefault(S2I[k[0]], []).append(A)
    return {c: np.concatenate(v) for c, v in out.items()}
def any_within(x, N):  return np.array([x[s:s + N].any() for s in range(len(x) - N + 1)]) if len(x) >= N else np.array([])
def all_fail(x, N):    return np.array([(~x[s:s + N]).all() for s in range(len(x) - N + 1)]) if len(x) >= N else np.array([])
def two_of_three(x):   return np.array([x[s:s + 3].sum() >= 2 for s in range(len(x) - 2)]) if len(x) >= 3 else np.array([])
SPLITS = {"paper split": ([2, 14, 26, 50, 62], [38], [8, 20, 32, 44, 56]), "confirmation split": ([8, 26, 44, 62], [32], [14, 20, 38, 50, 56])}
RS, ERRS2 = [], []; NB = [1, 3, 5, 10]
import traceback
for sname, (gal, val, tst) in SPLITS.items():
    for h in tqdm(SER, desc=f"H2 {sname[:5]}"):
        try:
            hi = S2I[h]; enr = [k for k in keys(gal) if k[0] != h]; ref = M10(enr, 256, False)
            Gh = [g for g in (feats(k, repS, 256, 32) for k in keys(gal) if k[0] == h) if len(g)]; zh = ref.sc.transform(np.concatenate(Gh)).mean(0)
            dist = {c: float((zh - ref.a[c]) @ ref.P @ (zh - ref.a[c])) for c in ref.cls}; nn1 = min(dist, key=dist.get)
            m = M10(enr, 256, True); s2 = Stage2(m, enr); yv, Sv, Dv = m.run(val); kv = yv != hi; yv, Sv, Dv = yv[kv], Sv[kv], Dv[kv]; iv = np.arange(len(yv))
            mk = np.ones_like(Sv, bool); mk[iv, yv] = False; mk[:, hi] = False; t = thr_for_far(Sv[mk], 0.001); t = np.nextafter(0, 1) if t <= 0 else t
            Gv = s2.dist(val)[kv]; rad = (t, np.quantile(Dv[iv, yv], 0.99), np.quantile(Gv[iv, yv], 0.99))
            for sysn, use in [("S1 only", False), ("S1 + S2 graph verifier", True)]:
                seq = seq_decisions(m, s2, tst, rad, use)
                if hi not in seq: continue
                att = seq[hi][:, nn1]; gen = [seq[c][:, c] for c in seq if c != hi]
                row = dict(split=sname, system=sysn, attacker=h)
                for N in NB:
                    a = any_within(att, N); g = np.concatenate([all_fail(x, N) for x in gen])
                    row[f"breach_within_{N}"] = a.mean() * 100 if len(a) else np.nan; row[f"genuine_lockout_after_{N}"] = g.mean() * 100 if len(g) else np.nan
                a3 = two_of_three(att); g3 = [two_of_three(x) for x in gen]
                row["attacker_session_opened_2of3"] = a3.mean() * 100 if len(a3) else np.nan
                row["genuine_session_drop_per_window"] = np.mean(np.concatenate([~x for x in g3 if len(x)])) * 100
                RS.append(row)
        except Exception: ERRS2.append(f"{sname} | {h} | " + traceback.format_exc()[-600:])
H2 = pd.DataFrame(RS); H2.to_csv(os.path.join(WORK, "H2_sessions.csv"), index=False)
print(f"H2 finished: {len(RS)} rows saved, {len(ERRS2)} rounds failed" + ("" if not ERRS2 else "\nFIRST ERROR:\n" + ERRS2[0]))
print("\n=== H2. SESSION-LEVEL SECURITY — 256-packet windows, unknown attacker claims its closest identity; averaged over 16 attackers (%) ===")
print(H2.groupby(["split", "system"], sort=False).mean(numeric_only=True).round(2).T.to_string())
print("-> breach_within_N: chance an unknown look-alike gets in at least once in N tries; genuine_lockout_after_N: chance a real device fails N in a row.")
