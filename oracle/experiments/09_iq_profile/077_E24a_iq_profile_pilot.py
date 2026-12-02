"""E24a. PILOT: PER-SUBCARRIER I/Q-IMBALANCE PROFILE — is there radio-specific information beyond the one-number IQ trait?

Stage E24a of the ORACLE authentication pipeline (stage 77 of 82 in run order).
Source: notebook cell(s) 108. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== E24a. PILOT: PER-SUBCARRIER I/Q-IMBALANCE PROFILE — is there radio-specific information beyond the one-number IQ trait? =====================
# Physics: the transmitter's I/Q mixer and its I and Q filters create, on every subcarrier pair (+k, -k), an image term
#     Z(k) = a_k X(k) + b_k conj(X(-k)),     eps_k = b_k / a_k  (after LTF equalisation the channel cancels to first order)
# Today's trait 'iq_ratio' fits ONE eps for the whole frame. Here we fit eps_k for each of the 48 data subcarriers (24 mirrored pairs,
# both sides), per frame, with the same receiver (CFO, LTF channel, pilot phase, QPSK decisions). A physical model of filter mismatch
# predicts a SMOOTH profile:  eps_k ~ c0 + c1 * k  (gain/phase mismatch + delay mismatch between the I and Q paths).
# PILOT ONLY (exploratory, development data): 16 radios x 3 distances (2, 26, 62 ft) x 2 runs, first 2 M samples (~200 frames each).
# Questions: (1) is the profile stable within a radio and different between radios (beyond its average)? (2) is it smooth (physics fits)?
#            (3) does the profile shape identify radios at a distance never used for its centroid?
import numpy as np, pandas as pd, os
from tqdm import tqdm
assert all(v in globals() for v in ["man", "detect_frames", "robust_frames", "detect_modulation", "decide", "K_MAX", "K1", "FS", "_L"]), "run the receiver sections first"
# --- FIX: later cells overwrote receiver names (P0, DATA). Rebuild the receiver constants here under PRIVATE names. ---
FRAME_P = int(np.nanmedian(DIAG.median_frame_spacing)) if "DIAG" in globals() else 9600
P0 = FRAME_P
RX_KS = np.arange(-26, 27); RX_BIN = RX_KS % 64
RX_PIL = np.array([-21, -7, 7, 21]); RX_PREF = np.array([1, 1, 1, -1])
RX_USED = np.array([k for k in RX_KS if k != 0]); RX_DATA = np.array([k for k in RX_USED if k not in RX_PIL])
RX_POSD = np.array([k for k in RX_DATA if k > 0]); assert len(RX_DATA) == 48 and len(RX_POSD) == 24
DATA = RX_DATA                                                               # restore the receiver's DATA for later receiver cells
print("frame period:", FRAME_P, "samples | data subcarriers:", len(RX_DATA))
PILOT_D, PILOT_R, NS = [2, 26, 62], [1, 2], 2_000_000
pos, neg = RX_POSD % 64, (-RX_POSD) % 64; KK = np.r_[RX_POSD, -RX_POSD]      # subcarrier index of each of the 48 profile entries

def iq_profile(x, t1, K):
    """eps_k per frame for the 48 data subcarriers (24 mirrored pairs, both sides); NaN on deep-fade pairs"""
    n = np.arange(64); F = len(t1)
    l1 = x[t1[:, None] + n]; l2 = x[t1[:, None] + 64 + n]
    cfo0 = np.angle(np.sum(l2 * np.conj(l1), 1)) * FS / (2 * np.pi * 64)
    rot = lambda idx: np.exp(-2j * np.pi * cfo0[:, None] * (idx - t1[:, None]) / FS)
    Y = (np.fft.fft(l1 * rot(t1[:, None] + n), axis=1) + np.fft.fft(l2 * rot(t1[:, None] + 64 + n), axis=1)) / 2; ub = RX_BIN[RX_KS != 0]
    H = np.zeros_like(Y); H[:, ub] = Y[:, ub] / _L[RX_KS != 0]
    m = np.arange(K); sym0 = t1[:, None] + 128 + 80 * m[None, :]; idx = sym0[:, :, None] + 16 + n[None, None, :]
    S = np.fft.fft(x[idx] * np.exp(-2j * np.pi * cfo0[:, None, None] * (idx - t1[:, None, None]) / FS), axis=2)
    Hs = H[:, None, :]; Z = np.where(np.abs(Hs) > 0, S / np.where(np.abs(Hs) > 0, Hs, 1), 0)
    zp = Z[:, :, RX_PIL % 64] * RX_PREF; th = np.unwrap(np.angle(zp.sum(2) ** 2), axis=1) / 2
    amp = np.abs(zp).mean(2); Z = Z * np.exp(-1j * th)[:, :, None] / (amp.mean(1)[:, None, None] + 1e-12)
    Zd = Z[:, 1:, :]; hm = np.abs(H[:, RX_DATA % 64]); good = hm >= 0.5 * np.median(hm, 1, keepdims=True)
    mod, _, _ = detect_modulation(Zd[:, :, RX_DATA % 64], good); Xh = decide(Zd, mod)
    medH = np.median(np.abs(H[:, RX_DATA % 64]), 1, keepdims=True)
    ok = (np.abs(H[:, pos]) >= 0.5 * medH) & (np.abs(H[:, neg]) >= 0.5 * medH)            # F x 24
    def ls(zb, xb, yb):                                                              # z = a x + b y  per (frame, pair) over symbols
        A11 = (np.abs(xb) ** 2).sum(1); A22 = (np.abs(yb) ** 2).sum(1); A12 = (np.conj(xb) * yb).sum(1)
        b1 = (np.conj(xb) * zb).sum(1); b2 = (np.conj(yb) * zb).sum(1); det = A11 * A22 - np.abs(A12) ** 2 + 1e-12
        a = (A22 * b1 - A12 * b2) / det; b = (A11 * b2 - np.conj(A12) * b1) / det; return b / (a + 1e-12)
    ep = ls(Zd[:, :, pos], Xh[:, :, pos], np.conj(Xh[:, :, neg])); en = ls(Zd[:, :, neg], Xh[:, :, neg], np.conj(Xh[:, :, pos]))
    eps = np.concatenate([ep, en], 1); eps[~np.concatenate([ok, ok], 1)] = np.nan
    return eps.astype(np.complex64), mod

pcache = os.path.join(WORK, "iq_profile_pilot.npz"); PROF = {}
if os.path.exists(pcache): PROF = np.load(pcache, allow_pickle=True)["PROF"].item(); print("resuming:", len(PROF))
todo = [r for r in man.itertuples() if r.dist in PILOT_D and r.run in PILOT_R and (r.serial, r.dist, r.run) not in PROF]
for i, r in enumerate(tqdm(todo, desc="per-subcarrier IQ profile (pilot)")):
    x = np.asarray(np.memmap(r.path, dtype=np.complex128, mode="r")[:NS]).astype(np.complex64)
    t1, q = detect_frames(x); t1 = t1[(q > 0.5) & (t1 >= 192)]
    if len(t1) < 0.6 * (len(x) // FRAME_P):
        t2, q2 = robust_frames(x); t2 = t2[q2 > 0.2]
        if len(t2) > len(t1): t1 = t2
    if len(t1) >= 2:
        sp = int(np.median(np.diff(t1))); K = int(max(8, min(K_MAX, (sp - 320) // 80 - 1))); t1 = t1[t1 + 128 + 80 * max(K, K1) + 80 < len(x)]
        eps, mod = iq_profile(x, t1, K); PROF[(r.serial, r.dist, r.run)] = eps
    del x
    if (i + 1) % 16 == 0 or i == len(todo) - 1: np.savez(pcache, PROF=np.array(PROF, dtype=object))
print("pilot recordings:", len(PROF), "| median frames:", int(np.median([len(v) for v in PROF.values()])))

# ---------- diagnostics on recording-level profiles ----------
keys_p = sorted(PROF); rec = {k: np.nanmean(PROF[k], 0) for k in keys_p}                     # 48 complex values per recording
kn = KK / 26.0                                                                                # normalised subcarrier position
Xd = np.c_[np.ones(48), kn]                                                                   # physics model eps_k = c0 + c1 k
def fit(e):
    w = np.isfinite(e); c = np.linalg.lstsq(Xd[w], e[w], rcond=None)[0]; res = e - Xd @ c
    r2 = 1 - np.nansum(np.abs(res) ** 2) / (np.nansum(np.abs(e - np.nanmean(e)) ** 2) + 1e-30); return c, res, r2
FIT = {k: fit(rec[k]) for k in keys_p}
D = pd.DataFrame([dict(radio=k[0], dist=k[1], run=k[2], c0_re=FIT[k][0][0].real, c0_im=FIT[k][0][0].imag,
                       c1_re=FIT[k][0][1].real, c1_im=FIT[k][0][1].imag, r2=FIT[k][2],
                       shape_spread=np.nanstd(np.abs(rec[k] - np.nanmean(rec[k]))), level=np.abs(np.nanmean(rec[k]))) for k in keys_p])
def between_share(col):
    g = D.groupby("radio")[col]; wv = g.var().mean(); bv = g.mean().var(); return bv / (bv + wv)
print("\n(1) share of variance that is BETWEEN radios (1 = pure identity, 0 = pure noise/distance), recording level:")
for col, lab in [("c0_re", "average IQ (re)  — today's trait"), ("c0_im", "average IQ (im)  — today's trait"),
                 ("c1_re", "profile SLOPE (re) — new"), ("c1_im", "profile SLOPE (im) — new")]:
    print(f"   {lab:34s} {between_share(col):.3f}")
print("\n(2) physics fit eps_k = c0 + c1*k : median R^2 of the profile SHAPE explained =", round(D.r2.median(), 3),
      "| median |profile - its average| =", round(D.shape_spread.median(), 5), "vs |average| =", round(D.level.median(), 5))
# (3) identification of the radio at 26 ft from centroids built at 2 and 62 ft only (16 radios, chance 6.25 %)
def ident(cols):
    tr, te = D[D.dist.isin([2, 62])], D[D.dist == 26]
    mu = tr.groupby("radio")[cols].mean(); sd = tr.groupby("radio")[cols].std().mean() + 1e-12
    pred = [mu.index[np.argmin((((mu - row[cols]) / sd) ** 2).sum(axis=1).values)] for _, row in te.iterrows()]
    return np.mean(np.array(pred) == te.radio.values) * 100
SH = pd.DataFrame({k: np.r_[(rec[k] - np.nanmean(rec[k])).real, (rec[k] - np.nanmean(rec[k])).imag] for k in keys_p}).T
for j in range(SH.shape[1]): D[f"s{j}"] = SH[j].values
scols = [f"s{j}" for j in range(SH.shape[1]) if D[f"s{j}"].notna().all()]
print("\n(3) identify the radio at 26 ft from centroids learned at 2 + 62 ft only (chance 6.25 %):")
print(f"   average IQ only (today's trait, 2 numbers)  : {ident(['c0_re', 'c0_im']):.1f} %")
print(f"   profile slope only (new, 2 numbers)         : {ident(['c1_re', 'c1_im']):.1f} %")
print(f"   average + slope (4 numbers)                 : {ident(['c0_re', 'c0_im', 'c1_re', 'c1_im']):.1f} %")
print(f"   full profile SHAPE, average removed ({len(scols)})  : {ident(scols):.1f} %")
D.to_csv(os.path.join(WORK, "E24a_iq_profile_pilot.csv"))
print("\nGO if: the slope/shape has a high between-radio share (> ~0.5) AND identifies radios well above chance at the unseen distance.")
