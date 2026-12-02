"""D2. STEP-UP AUTHENTICATION (accept / ask for a password / reject) + the SECURITY-USABILITY FRONTIER

Stage D2 of the ORACLE authentication pipeline (stage 32 of 82 in run order).
Source: notebook cell(s) 44. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== D2. STEP-UP AUTHENTICATION (accept / ask for a password / reject) + the SECURITY-USABILITY FRONTIER =====================
# Three zones for a claim, thresholds from 38 ft only:
#   ACCEPT        score >= the 0.1 % validation-FAR threshold (strict)
#   ASK PASSWORD  between the two thresholds (fingerprint unsure -> second factor, e.g. a password or token)
#   REJECT        score < the score that 99.5 % of genuine validation attempts exceed (almost no real user is rejected outright)
# Assumption stated in the paper: an impostor in the "ask" zone does not know the password, so only direct accepts are breaches;
# a real user in the "ask" zone gets in with the password (inconvenience, not a breach).
assert "ev" in globals(), "run P0 first"
ZR = []
for sc_ in ["S2", "S3", "S3b"]:
    tds = [62] if sc_ == "S3b" else D_TEST
    yv, Sv, _ = scores_m(BASE, sc_, D_VAL); yt, St, Rt = scores_m(BASE, sc_, tds); gv, iv = gen_imp(yv, Sv)
    hi, lo = thr_for_far(iv, 0.001), min(np.quantile(gv, 0.005), thr_for_far(iv, 0.001))
    i = np.arange(len(yt)); mk = np.ones_like(St, bool); mk[i, yt] = False; g, im = St[i, yt], St[mk]
    acc_n, att = pair_counts(yt, St >= hi); rate = np.where(att[:, None] > 0, acc_n / np.maximum(att[:, None], 1), np.nan); np.fill_diagonal(rate, np.nan)
    ZR.append(dict(scenario=SCEN_P[sc_], genuine_accepted=(g >= hi).mean() * 100, genuine_asked_password=((g >= lo) & (g < hi)).mean() * 100,
                   genuine_rejected=(g < lo).mean() * 100, impostor_accepted_BREACH=(im >= hi).mean() * 100,
                   impostor_asked_password=((im >= lo) & (im < hi)).mean() * 100, impostor_rejected=(im < lo).mean() * 100,
                   worst_pair_breach=np.nanmax(rate) * 100, genuine_attempts=len(g), impostor_attempts=len(im)))
ZT = pd.DataFrame(ZR).set_index("scenario")
print("=== D2. STEP-UP AUTHENTICATION — test (%); breach = impostor accepted WITHOUT a second factor ===")
print(ZT.round(3).to_string())
print("-> 'genuine_asked_password' is the usability cost; real users are locked out only in 'genuine_rejected'.")
ZT.to_csv(os.path.join(WORK, "D2_stepup.csv"))

# ---- frontier: every decision rule we tried, plotted on the baseline's GAR-FAR curve (S3 test) ----
import matplotlib.pyplot as plt
yt, St, Rt = scores_m(BASE, "S3", D_TEST); g, im = gen_imp(yt, St)
ths = np.unique(np.r_[g, im]); ths = ths[np.linspace(0, len(ths) - 1, min(len(ths), 4000)).astype(int)]
curve = np.array([((im >= t).mean() * 100, (g >= t).mean() * 100) for t in ths])
fig, ax = plt.subplots(figsize=(7.5, 5)); ax.plot(np.clip(curve[:, 0], 1e-3, None), curve[:, 1], "-", color="0.3", lw=1.5, label="global threshold (all operating points)")
pts = []
D_ = pd.DataFrame(ALLP); D_ = D_[(D_.scenario == SCEN_P["S3"]) & D_.operating_point.isin(["1 % val FAR", "0.1 % val FAR"])]
for _, r in D_.iterrows():
    if r.method.startswith("_") or "seed" in r.method: continue
    pts.append((r.method + " @ " + r.operating_point, r.FAR, r.GAR))
yv, Sv, _ = scores_m(BASE, "S3", D_VAL)
def bm_(S): out = np.full_like(S, -1.0); j = np.arange(len(S)); out[j, S.argmax(1)] = S[j, S.argmax(1)]; return out
_, ivb = gen_imp(yv, bm_(Sv)); tb = thr_for_far(ivb, 0.01); gb, ib = gen_imp(yt, bm_(St)); pts.append(("best match @ 1 % val FAR", (ib >= tb).mean() * 100, (gb >= tb).mean() * 100))
if all(v in globals() for v in ["calibrate", "accept"]):              # T3 from the A6 cell, if it ran in this session
    for far in [0.01, 0.001]:
        cal, _, _ = calibrate(yv, Sv, far); A = accept(St, *cal["T3"]); j = np.arange(len(yt)); mk = np.ones_like(A, bool); mk[j, yt] = False
        pts.append((f"T3 @ {far*100:g} % val FAR", A[mk].mean() * 100, A[j, yt].mean() * 100))
for lab_, x_, y_ in pts:
    ax.plot(max(x_, 1e-3), y_, "o", ms=6); ax.annotate(lab_.replace("B0 baseline LDA (A1/A2)", "baseline"), (max(x_, 1e-3), y_), fontsize=6, xytext=(4, -3), textcoords="offset points")
ax.set_xscale("log"); ax.set_xlabel("FAR on test (%, log scale)"); ax.set_ylabel("GAR on test (%)"); ax.set_ylim(80, 100.5)
ax.set_title("S3 never-enrolled distances: every rule lies on (or below) the global-threshold curve"); ax.grid(alpha=0.3); ax.legend(loc="lower right", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(WORK, "D2_frontier.png"), dpi=200); plt.show()
