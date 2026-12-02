"""C2 check: (1) did the conditioning finish?  (2) is best match better than simply a stricter global threshold?

Stage C2b of the ORACLE authentication pipeline (stage 17 of 82 in run order).
Source: notebook cell(s) 27. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===== C2 check: (1) did the conditioning finish?  (2) is best match better than simply a stricter global threshold? =====
need = [(k, L) for k in keys(D_GAL) for L in LEVELS2 if L < snr_of(k) - 0.5]
miss = [(k, L) for k, L in need if (k, L, "noise") not in AUG2]
print(f"(1) conditioned copies: {len(need) - len(miss)} of {len(need)} done" + ("" if not miss else f" -> {len(miss)} MISSING: run the C2 cell again"))
yv, Sv, _ = scores2(D_GAL, None, D_VAL); yt, St, Rt = scores2(D_GAL, None, D_TEST)
Svb, Stb = bm2(Sv), bm2(St); _, ivb = gen_imp(yv, Svb); tb = thr_for_far(ivb, 0.01); vg = (gen_imp(yv, Svb)[0] >= tb).mean() * 100
tg = global_at_gar(yv, Sv, vg)                                           # plain global threshold with the SAME validation GAR as best match
AB, AG = Stb >= tb, St >= tg; i = np.arange(len(yt)); mk = np.ones_like(AB, bool); mk[i, yt] = False
codes, uniq = pd.factorize(Rt); Bi = np.random.default_rng(0).integers(0, len(uniq), (4000, len(uniq)))
def rr(A_):
    g = np.bincount(codes, A_[i, yt].astype(float)); gn = np.bincount(codes); f = np.bincount(codes, (A_ & mk).sum(1)); fn = np.bincount(codes, mk.sum(1))
    return g[Bi].sum(1) / gn[Bi].sum(1) * 100, f[Bi].sum(1) / fn[Bi].sum(1) * 100
(gB, fB), (gG, fG) = rr(AB), rr(AG)
print(f"\n(2) S3 8-56 ft test; both thresholds give the same 38 ft validation GAR ({vg:.1f} %):")
for nm, S_, t in [("B0 + best match (1 % val FAR)", Stb, tb), ("B0 stricter global threshold, same val GAR", St, tg)]:
    r = ev(yt, S_, Rt, t); print(f"   {nm:45s} GAR {r['GAR']:.2f} ({r['GAR_CI']}) | FAR {r['FAR']:.3f} ({r['FAR_CI']}) | worst pair {r['worst_pair_FAR']:.1f} % {r['worst_pair']} {r['worst_acc_att']} | pairs {r['pairs_accepted']}")
print(f"   best match minus stricter threshold: dGAR {np.mean(gB - gG):+.2f} ({np.percentile(gB - gG, 2.5):+.2f} to {np.percentile(gB - gG, 97.5):+.2f}), "
      f"dFAR {np.mean(fB - fG):+.3f} ({np.percentile(fB - fG, 2.5):+.3f} to {np.percentile(fB - fG, 97.5):+.3f})")
print("   -> dFAR CI entirely below 0 = best match helps beyond strictness; CI containing 0 = it is just a stricter threshold")
