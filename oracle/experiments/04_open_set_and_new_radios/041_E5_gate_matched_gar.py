"""E5. (a) GATE vs NO GATE AT THE SAME GAR  (b) ARE D58 AND D79 SEPARABLE AT ALL?

Stage E5 of the ORACLE authentication pipeline (stage 41 of 82 in run order).
Source: notebook cell(s) 53. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== E5. (a) GATE vs NO GATE AT THE SAME GAR  (b) ARE D58 AND D79 SEPARABLE AT ALL? =====================
assert "FrozenN" in globals(), "run E2 first"
from sklearn.metrics import roc_auc_score
# ---- (a) analysis-only, like A7: the no-gate threshold is set on TEST so known GAR equals the gate system's GAR ----
R7 = []
for n_ in [256, 512]:
    for h in tqdm(SER, desc=f"{n_} packets"):
        hi = S2I[h]; oc = np.arange(len(SER)) != hi; m = FrozenN([k for k in keys(D_GAL) if k[0] != h], n_)
        yv, Sv, Dv = m.run(D_VAL); kv = yv != hi; yv, Sv, Dv = yv[kv], Sv[kv], Dv[kv]; iv = np.arange(len(yv))
        mkv = np.ones_like(Sv, bool); mkv[iv, yv] = False; mkv[:, hi] = False; tau = thr_for_far(Sv[mkv], 0.001); r = np.quantile(Dv[iv, yv], 0.99)
        yt, St, Dt = m.run(D_TEST); i = np.arange(len(yt)); kn = yt != hi; mk = np.ones_like(St, bool); mk[i, yt] = False
        Ag = (St >= tau) & (Dt <= r); gar = Ag[i, yt][kn].mean()
        g_ = np.sort(St[i, yt][kn])[::-1]; tm = g_[int(np.clip(np.ceil(gar * len(g_)) - 1, 0, len(g_) - 1))]
        An = St >= tm
        for nm, A in [("gate (99 %, 38 ft)", Ag), ("no gate, same GAR", An)]:
            R7.append(dict(packets=n_, system=nm, attacker=h, known_GAR=A[i, yt][kn].mean() * 100,
                           insider_FAR=A[kn][(mk & oc[None])[kn]].mean() * 100, unknown_FAR=A[~kn][:, oc].mean() * 100,
                           unknown_worst_target=A[~kn][:, oc].mean(0).max() * 100))
E5 = pd.DataFrame(R7); g = E5.groupby(["packets", "system"], sort=False)
T5 = g[["known_GAR", "insider_FAR", "unknown_FAR"]].mean(); T5["worst_twin"] = g["unknown_worst_target"].max()
T5["fully_blocked"] = g["unknown_FAR"].apply(lambda s: int((s == 0).sum()))
print("=== E5a. GATE vs NO GATE AT THE SAME KNOWN GAR (analysis; averaged over 16 unknown attackers, %) ===")
print(T5.round(2).to_string())
# ---- (b) D58 vs D79: separability of each trait at every distance (0.5 = identical, 1.0 = perfectly separable) ----
NM = names_of(repS) if "names_of" in globals() else NAMES
a, b = "3123D58", "3123D79"; ROWS_ = {}
lda2 = LDA_(solver="lsqr", shrinkage="auto").fit(*(lambda G: (np.concatenate([x for x, _ in G]), np.concatenate([np.full(len(x), c) for x, c in G])))(
    [(feats(k, repS, nS, max(1, nS // 8)), int(k[0] == a)) for k in keys(D_GAL) if k[0] in (a, b) and len(feats(k, repS, nS))]))
for d in sorted(DIST):
    Xa = np.concatenate([feats(k, repS, nS) for k in keys([d]) if k[0] == a] or [np.zeros((0, len(NM)))])
    Xb = np.concatenate([feats(k, repS, nS) for k in keys([d]) if k[0] == b] or [np.zeros((0, len(NM)))])
    if len(Xa) < 2 or len(Xb) < 2: continue
    yy = np.r_[np.ones(len(Xa)), np.zeros(len(Xb))]; X = np.r_[Xa, Xb]; col = {}
    for j, nm in enumerate(NM): u = roc_auc_score(yy, X[:, j]); col[nm] = max(u, 1 - u)
    col["ALL 11 combined (LDA on gallery, D58 vs D79 only)"] = roc_auc_score(yy, lda2.decision_function(X))
    ROWS_[f"{d} ft"] = col
SEP = pd.DataFrame(ROWS_)
print("\n=== E5b. D58 vs D79 — separability per trait and distance (AUC: 0.5 = identical, 1.0 = perfectly separable) ===")
print(SEP.round(2).to_string())
E5.to_csv(os.path.join(WORK, "E5a_gate_matched_gar.csv")); SEP.to_csv(os.path.join(WORK, "E5b_D58_vs_D79_separability.csv"))
