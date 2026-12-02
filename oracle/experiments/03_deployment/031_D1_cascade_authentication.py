"""D1. CASCADE AUTHENTICATION ("speculative" early decisions): decide fast when sure, wait when unsure

Stage D1 of the ORACLE authentication pipeline (stage 31 of 82 in run order).
Source: notebook cell(s) 42. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== D1. CASCADE AUTHENTICATION ("speculative" early decisions): decide fast when sure, wait when unsure =====================
# The final system (11 traits + LDA + one global threshold) normally decides after N packets (S3: 256). Here the receiver looks
# at the SAME decision window in stages: after the first 16 packets, then 64, then all N. At each early stage it
#   ACCEPTS the claim only if the score is above a threshold 10x stricter than the final one (validation FAR target / 10),
#   REJECTS it only if the score is below the lowest 0.5 % of genuine validation scores at that stage,
#   otherwise keeps listening. At the last stage the normal threshold decides.
# One LDA per stage, all trained on the paper's gallery; every threshold comes from 38 ft only (rules fixed in advance).
# Reported: GAR, FAR, worst pair and AVERAGE PACKETS NEEDED vs the normal single-stage system, at 1 % and 0.1 % validation FAR.
assert "ev" in globals(), "run P0 first"
repD, _, ND = cfg("S3"); STAGES = [s for s in [16, 64] if s < ND] + [ND]
_DM = {}
def stage_model(gal, n):
    if (tuple(gal), n) not in _DM: _DM[(tuple(gal), n)] = fit_scorer(BASE, IDENT, keys(gal), repD, n, "all")[0]
    return _DM[(tuple(gal), n)]
def stage_scores(gal, ds):
    """for every decision window of ND packets: the claim scores using its first 16, first 64 and all ND packets"""
    Y, R, S = [], [], {n: [] for n in STAGES}
    for k in keys(ds):
        A = arr(k, repD); st = np.arange(0, len(A) - ND + 1, ND)
        if not len(st): continue
        for n in STAGES: S[n].append(stage_model(gal, n)(np.stack([A[s:s + n].mean(0) for s in st])))
        Y.append(np.full(len(st), S2I[k[0]])); R += [f"{k[0]}|{k[1]}|{k[2]}"] * len(st)
    return np.concatenate(Y), {n: np.concatenate(v) for n, v in S.items()}, np.array(R)
def cascade(S, th):
    """returns acceptance matrix and packets used per (decision, claim)"""
    acc = np.zeros_like(S[ND], bool); used = np.full(S[ND].shape, ND, float); open_ = np.ones_like(acc)
    for n in STAGES[:-1]:
        a = open_ & (S[n] >= th[n]["accept"]); r = open_ & (S[n] < th[n]["reject"])
        acc |= a; used[a | r] = n; open_ &= ~(a | r)
    acc |= open_ & (S[ND] >= th[ND]["accept"]); return acc, used
CAS = []
for scn, gal, tds in [("S3 8-56 ft", D_GAL, D_TEST), ("S3b 62 ft (exploratory)", GAL62, [62])]:
    yv, Sv, _ = stage_scores(gal, D_VAL); yt, St, Rt = stage_scores(gal, tds)
    if scn.startswith("S3 "):                                            # the last stage must be exactly the paper's system
        yb, Sb, _ = scores_m(BASE, "S3", D_TEST); print("final stage identical to the paper's S3 scores:", bool(np.allclose(Sb, St[ND])))
    for far in [0.01, 0.001]:
        th = {}
        for n in STAGES:
            g_, i_ = gen_imp(yv, Sv[n])
            th[n] = dict(accept=thr_for_far(i_, far if n == ND else far / 10), reject=np.quantile(g_, 0.005) if n != ND else -np.inf)
        for nm, (A, used) in [("single stage (paper)", (St[ND] >= th[ND]["accept"], np.full(St[ND].shape, ND, float))), ("cascade", cascade(St, th))]:
            P = np.where(A, 1.0, 0.0); m = ev(yt, P, Rt, 0.5); i = np.arange(len(yt))
            gen_used = used[i, yt]; mk = np.ones_like(A, bool); mk[i, yt] = False
            CAS.append(dict(test=scn, target=f"{far*100:g} % val FAR", system=nm, GAR=m["GAR"], GAR_CI=m["GAR_CI"], FAR=m["FAR"], FAR_CI=m["FAR_CI"],
                            worst_pair=m["worst_pair_FAR"], pairs_accepted=m["pairs_accepted"], packets_genuine=gen_used.mean(), packets_impostor=used[mk].mean(),
                            genuine_decided_at_first_stage=(gen_used == STAGES[0]).mean() * 100 if len(STAGES) > 1 else np.nan))
CT = pd.DataFrame(CAS).set_index(["test", "target", "system"])
print(f"\n=== D1. CASCADE vs SINGLE-STAGE — stages {STAGES} packets; thresholds from 38 ft (%; packets = average packets listened to) ===")
print(CT.round(3).to_string())
print("-> a useful cascade keeps GAR / FAR / worst pair about the same while needing far fewer packets on average (faster authentication).")
CT.to_csv(os.path.join(WORK, "D1_cascade.csv"))
