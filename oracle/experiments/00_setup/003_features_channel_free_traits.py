"""Channel removal (LTF estimate, equalization, pilot tracking) and the per-frame transmitter traits

Stage features of the ORACLE authentication pipeline (stage 3 of 82 in run order).
Source: notebook cell(s) 5. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
def frame_features(x, t1):
    """x: one recording; t1: LTF start of each frame. -> dict of per-frame feature arrays."""
    n = np.arange(64)
    l1 = x[t1[:, None] + n]; l2 = x[t1[:, None] + 64 + n]
    cfo = np.angle(np.sum(l2 * np.conj(l1), 1)) * FS / (2 * np.pi * 64)                       # Hz
    rot = lambda idx: np.exp(-2j * np.pi * cfo[:, None] * (idx - t1[:, None]) / FS)
    Y1 = np.fft.fft(l1 * rot(t1[:, None] + n), axis=1); Y2 = np.fft.fft(l2 * rot(t1[:, None] + 64 + n), axis=1)
    Y = (Y1 + Y2) / 2
    H = np.zeros_like(Y); H[:, BIN[KS != 0]] = Y[:, BIN[KS != 0]] / _L[KS != 0]                  # channel estimate
    gain = np.abs(H[:, USED % 64]).mean(1)
    dc = np.abs(Y[:, 0]) / (np.abs(H[:, [1, 63]]).mean(1) + 1e-12)                             # LO leakage / channel gain at DC
    # OFDM symbols after the LTF (SIGNAL + data), equalized
    m = np.arange(K1); start = t1[:, None] + 128 + 80 * m[None, :] + 16                          # skip each 16-sample cyclic prefix
    idx = start[:, :, None] + n[None, None, :]
    S = np.fft.fft(x[idx] * np.exp(-2j * np.pi * cfo[:, None, None] * (idx - t1[:, None, None]) / FS), axis=2)
    Hs = H[:, None, :]; Z = np.where(np.abs(Hs) > 0, S / np.where(np.abs(Hs) > 0, Hs, 1), 0)
    zp = Z[:, :, PIL % 64] * PREF                                                              # pilots (sign of the polarity seq. cancels below)
    q = zp.sum(2); th = np.unwrap(np.angle(q ** 2), axis=1) / 2                                 # common phase per symbol
    phi = np.unwrap(np.angle(zp[:, :, 3] * np.conj(zp[:, :, 0])), axis=1)                      # phase difference pilot +21 vs -21
    amp = np.abs(zp).mean(2)
    mm = m - m.mean(); slope = lambda a: (a * mm).sum(1) / (mm ** 2).sum()
    zd = Z[:, 1:, DATA % 64]
    kurt = (np.abs(zd) ** 4).mean((1, 2)) / ((np.abs(zd) ** 2).mean((1, 2)) ** 2 + 1e-20)
    zpos = Z[:, 1:, POSD % 64]; zneg = Z[:, 1:, (-POSD) % 64]
    img = (zpos * zneg).sum(1) / np.sqrt((np.abs(zpos) ** 2).sum(1) * (np.abs(zneg) ** 2).sum(1) + 1e-20)   # (frames, 22) image correlation
    groups = [POSD <= 6, (POSD > 7) & (POSD <= 13), (POSD > 13) & (POSD < 21), POSD > 21]
    iq = [img.mean(1)] + [img[:, g].mean(1) for g in groups]
    cf = np.stack([cfo / 1e3, dc, slope(th), slope(phi), slope(amp), amp.mean(1), kurt] + [f(v) for v in iq for f in (np.real, np.imag)], 1)
    hshape = np.abs(H[:, USED % 64]) / (gain[:, None] + 1e-12)
    # BEFORE-filter features on the raw 1024 samples from the frame start (the features used in earlier notebooks)
    seg = x[(t1 - 192)[:, None] + np.arange(1024)]; xn = seg / np.sqrt((np.abs(seg) ** 2).mean(1, keepdims=True) + 1e-20)
    raw = [np.abs(xn.mean(1)), np.abs((xn ** 2).mean(1))]
    for k in [1, 2, 4, 8, 16, 32, 64]:
        r = (xn[:, k:] * np.conj(xn[:, :-k])).mean(1); raw += [r.real, r.imag]
    return dict(cf=cf.astype(np.float32), hshape=hshape.astype(np.float32), raw=np.stack(raw, 1).astype(np.float32))
# ======================= v2 features =======================
def _grid(levels): v = np.array(levels, float); P = (v[:, None] + 1j * v[None, :]).ravel(); return P / np.sqrt(np.mean(np.abs(P) ** 2))
CONST = {"BPSK": np.array([-1, 1], complex), "QPSK": _grid([-1, 1]), "16QAM": _grid([-3, -1, 1, 3]), "64QAM": _grid([-7, -5, -3, -1, 1, 3, 5, 7])}
def decide(Z, name):
    P = CONST[name]; flat = Z.reshape(-1)
    if name == "BPSK": return np.where(flat.real >= 0, 1, -1).astype(complex).reshape(Z.shape)
    if name == "QPSK": return ((np.sign(flat.real) + 1j * np.sign(flat.imag)) / np.sqrt(2)).reshape(Z.shape)
    lv = np.unique(P.real); q = lambda a: lv[np.abs(a[:, None] - lv[None]).argmin(1)]
    return (q(flat.real) + 1j * q(flat.imag)).reshape(Z.shape)
def detect_modulation(Zd, good):
    """pick the constellation whose decision error is smallest relative to its own point spacing (only on subcarriers
    where the channel is not in a deep fade, so noise enhancement does not mislead it)"""
    a = Zd[np.broadcast_to(good[:, None, :], Zd.shape)]
    a = a[np.random.default_rng(0).permutation(len(a))[:40000]]
    m2 = np.mean(np.abs(a) ** 2); imp = np.abs(np.mean(a ** 2)) / m2
    if imp > 0.5: return "BPSK", imp, imp
    ratio = {}
    for nm in ["QPSK", "16QAM", "64QAM"]:
        P = CONST[nm]; dmin = np.min(np.abs(P[:, None] - P[None])[~np.eye(len(P), dtype=bool)])
        ratio[nm] = np.sqrt(np.mean(np.abs(a - decide(a, nm)) ** 2)) / (dmin / 2)
    return min(ratio, key=ratio.get), ratio, imp

def smooth_channel(H, W):
    """average each frame's channel estimate with its W-1 neighbours, after aligning their common phase"""
    out = np.zeros_like(H); cnt = np.zeros((len(H), 1))
    for o in range(-(W // 2), W - W // 2):
        j = np.clip(np.arange(len(H)) + o, 0, len(H) - 1)
        ph = np.exp(-1j * np.angle(np.sum(H[j] * np.conj(H), 1, keepdims=True)))
        out += H[j] * ph; cnt += 1
    return out / cnt

def frame_features_v2(x, t1, K, w_avg=1):
    n = np.arange(64); F = len(t1)
    l1 = x[t1[:, None] + n]; l2 = x[t1[:, None] + 64 + n]
    cfo0 = np.angle(np.sum(l2 * np.conj(l1), 1)) * FS / (2 * np.pi * 64)                     # coarse CFO from the LTF (v1)
    rot = lambda idx: np.exp(-2j * np.pi * cfo0[:, None] * (idx - t1[:, None]) / FS)
    Y1 = np.fft.fft(l1 * rot(t1[:, None] + n), axis=1); Y2 = np.fft.fft(l2 * rot(t1[:, None] + 64 + n), axis=1)
    Y = (Y1 + Y2) / 2; ub = BIN[KS != 0]
    snr_db = 10 * np.log10(np.mean(np.abs(Y[:, ub]) ** 2, 1) / (np.mean(np.abs(Y1[:, ub] - Y2[:, ub]) ** 2, 1) / 4 + 1e-20) + 1e-12)
    H = np.zeros_like(Y); H[:, ub] = Y[:, ub] / _L[KS != 0]
    if w_avg > 1: H = smooth_channel(H, w_avg)
    m = np.arange(K); sym0 = t1[:, None] + 128 + 80 * m[None, :]                                 # start of each symbol (incl. CP)
    # independent CFO from the cyclic prefixes (last 8 CP samples vs their copies 64 later), all K symbols
    cpi = sym0[:, :, None] + 8 + np.arange(8)[None, None, :]
    cfo_cp = np.angle((x[cpi + 64] * np.conj(x[cpi])).sum((1, 2))) * FS / (2 * np.pi * 64)
    idx = sym0[:, :, None] + 16 + n[None, None, :]
    S = np.fft.fft(x[idx] * np.exp(-2j * np.pi * cfo0[:, None, None] * (idx - t1[:, None, None]) / FS), axis=2)
    Hs = H[:, None, :]; Z = np.where(np.abs(Hs) > 0, S / np.where(np.abs(Hs) > 0, Hs, 1), 0)
    zp = Z[:, :, PIL % 64] * PREF
    th = np.unwrap(np.angle(zp.sum(2) ** 2), axis=1) / 2                                         # common phase per symbol
    mm = m - m.mean(); slope = lambda a: (a * mm).sum(1) / (mm ** 2).sum()
    th_sl = slope(th); cfo_fine = cfo0 + th_sl * FS / (2 * np.pi * 80)                          # pilot-refined CFO
    resid = th - th.mean(1, keepdims=True) - th_sl[:, None] * mm[None]
    phase_noise = resid.std(1)
    phi = np.unwrap(np.angle(zp[:, :, 3] * np.conj(zp[:, :, 0])), axis=1); sfo = slope(phi)     # sampling-clock drift
    amp = np.abs(zp).mean(2); amp_drift = slope(amp) / (amp.mean(1) + 1e-12)
    Z = Z * np.exp(-1j * th)[:, :, None] / (amp.mean(1)[:, None, None] + 1e-12)                 # remove common phase, unit pilot power
    Zd = Z[:, 1:, :]                                                                             # data symbols (symbol 0 = SIGNAL)
    hm = np.abs(H[:, DATA % 64]); good = hm >= 0.5 * np.median(hm, 1, keepdims=True)
    mod, _, _ = detect_modulation(Zd[:, :, DATA % 64], good)
    Xh = decide(Zd, mod)
    pos, neg = POSD % 64, (-POSD) % 64
    # I/Q imbalance: Z(k) = a X(k) + b conj(X(-k)) on mirrored data subcarriers, least squares per frame
    Hp, Hn = np.abs(H[:, pos]), np.abs(H[:, neg]); medH = np.median(np.abs(H[:, DATA % 64]), 1, keepdims=True)
    pair_ok = ((Hp >= 0.5 * medH) & (Hn >= 0.5 * medH)).astype(float)                         # skip deep-fade subcarrier pairs
    w = np.broadcast_to(np.concatenate([pair_ok, pair_ok], 1)[:, None, :], (F, Zd.shape[1], 2 * len(pos))).reshape(F, -1)
    zz = np.concatenate([Zd[:, :, pos], Zd[:, :, neg]], 2).reshape(F, -1) * w
    x1 = np.concatenate([Xh[:, :, pos], Xh[:, :, neg]], 2).reshape(F, -1)
    x2 = np.conj(np.concatenate([Xh[:, :, neg], Xh[:, :, pos]], 2)).reshape(F, -1) * w; x1 = x1 * w
    A11 = (np.abs(x1) ** 2).sum(1); A22 = (np.abs(x2) ** 2).sum(1); A12 = (np.conj(x1) * x2).sum(1)
    b1 = (np.conj(x1) * zz).sum(1); b2 = (np.conj(x2) * zz).sum(1); det = A11 * A22 - np.abs(A12) ** 2 + 1e-12
    a = (A22 * b1 - A12 * b2) / det; b = (A11 * b2 - np.conj(A12) * b1) / det
    iq = b / (a + 1e-12)
    # amplifier compression (QAM only): gain on the outer constellation points vs the inner ones
    if mod in ("16QAM", "64QAM"):
        r = np.abs(Xh); hi = r > np.quantile(np.abs(CONST[mod]), 0.75); lo = r < np.quantile(np.abs(CONST[mod]), 0.25)
        g = np.where(good[:, None, :], np.abs(Zd[:, :, DATA % 64]) / (r[:, :, DATA % 64] + 1e-12), np.nan)
        hi, lo = hi[:, :, DATA % 64], lo[:, :, DATA % 64]
        pa = np.nanmean(np.where(hi, g, np.nan), (1, 2)) / (np.nanmean(np.where(lo, g, np.nan), (1, 2)) + 1e-12)
    else:
        pa = np.zeros(F)
    dcc = Y[:, 0] / ((H[:, 1] + H[:, 63]) / 2 + 1e-12)                                          # LO leakage, channel-normalised
    evm = np.sum(np.abs(zz - a[:, None] * x1 - b[:, None] * x2) ** 2, 1) / (w.sum(1) + 1e-12)                       # diagnostic only (depends on SNR)
    cf2 = np.stack([cfo_fine / 1e3, cfo_cp / 1e3, sfo, dcc.real, dcc.imag, iq.real, iq.imag, np.abs(iq),
                    np.nan_to_num(pa), phase_noise, amp_drift], 1)
    return cf2.astype(np.float32), mod, float(np.mean(evm)), float(np.median(snr_db))
CF2_NAMES = ["cfo_fine_khz", "cfo_cp_khz", "clock_drift", "lo_leak_re", "lo_leak_im", "iq_ratio_re", "iq_ratio_im",
             "iq_ratio_abs", "amp_compression", "phase_noise", "pilot_amp_drift"]
CF_NAMES = ["cfo_khz", "dc_leak", "phase_drift", "clock_drift", "pilot_amp_drift", "pilot_amp", "kurtosis"] + \
           [f"iq_img_{g}_{p}" for g in ["all", "k1-6", "k8-13", "k14-20", "k22-26"] for p in ("re", "im")]

from scipy.signal import fftconvolve
P0 = int(np.nanmedian(DIAG.median_frame_spacing))                    # frame period measured in section 1 (real data)
print("frame period used by the robust finder:", P0, "samples")
def robust_frames(x, P=P0, search=24):
    """weak signals: sum the LTF matched filter over many frame periods, then track every frame within +-search samples"""
    c = np.abs(fftconvolve(x, np.conj(LTF_T[::-1]), mode="valid")); pair = c[:-64] + c[64:]
    blk = pair[: min(len(pair), 50 * (P + 16))]; best = (-1, P, 0)
    for Pc in range(P - 12, P + 13):
        nf = len(blk) // Pc
        if nf < 3: continue
        sc = blk[: nf * Pc].reshape(nf, Pc).sum(0); ph = int(sc.argmax())
        if sc[ph] > best[0]: best = (sc[ph], Pc, ph)
    _, Pb, t = best; out = []
    while t < 192: t += Pb
    while t + 128 + 80 * K_MAX + 80 + search < len(x):
        lo = max(0, t - search); t = lo + int(pair[lo:t + search + 1].argmax()); out.append(t); t += Pb
    t1 = np.array(out, np.int64)
    if len(t1) == 0: return t1, np.zeros(0)
    nrm = np.linalg.norm(LTF_T); i64 = np.arange(64)
    s1 = x[t1[:, None] + i64]; s2 = x[t1[:, None] + 64 + i64]
    q1 = np.abs(s1 @ np.conj(LTF_T)) / (np.linalg.norm(s1, axis=1) * nrm + 1e-20); q2 = np.abs(s2 @ np.conj(LTF_T)) / (np.linalg.norm(s2, axis=1) * nrm + 1e-20)
    return t1, np.minimum(q1, q2)

cache = os.path.join(WORK, f"frame_features_final_{N_READ}_{K_MAX}.npz")
v2cache = os.path.join(V2_WORK, f"frame_features_v2_{N_READ}_{K_MAX}.npz")
FF, RMS, INFO = {}, {}, {}
if os.path.exists(cache):
    z = np.load(cache, allow_pickle=True); FF, RMS, INFO = z["FF"].item(), z["RMS"].item(), z["INFO"].item(); print("loaded", len(FF), "recordings from", cache)
elif os.path.exists(v2cache):
    z = np.load(v2cache, allow_pickle=True); FF, RMS, INFO = z["FF"].item(), z["RMS"].item(), z["INFO"].item()
    for k in INFO: INFO[k].setdefault("detector", "standard"); INFO[k].setdefault("chan_avg", 1)
    print("reusing", len(FF), "recordings from the v2 run:", v2cache)
EXPECTED = N_READ // P0
weak = lambda k: FF.get(k) is None or INFO.get(k, {}).get("frames", 0) < 0.6 * EXPECTED
todo = [r for r in man.itertuples() if (r.serial, r.dist, r.run) not in FF or (weak((r.serial, r.dist, r.run)) and not INFO[(r.serial, r.dist, r.run)].get("final", False))]
print(f"recordings to (re)process: {len(todo)}  (new, skipped or with < 60 % of the expected {EXPECTED} frames)")
t0 = time.time()
for i, r in enumerate(tqdm(todo, desc="filter + features")):
    x = read(r.path); k = (r.serial, r.dist, r.run); RMS[k] = float(np.sqrt(np.mean(np.abs(x) ** 2)))
    t1, q = detect_frames(x); t1 = t1[(q > 0.5) & (t1 >= 192)]; det = "standard"
    if len(t1) < 0.6 * EXPECTED:
        t2, q2 = robust_frames(x); t2 = t2[q2 > 0.2]
        if len(t2) > len(t1): t1, det = t2, "robust (period-summed matched filter)"
    if len(t1) >= 2:
        sp = int(np.median(np.diff(t1))); K = int(max(8, min(K_MAX, (sp - 320) // 80 - 1)))
        t1 = t1[t1 + 128 + 80 * max(K, K1) + 80 < len(x)]
        d = frame_features(x, t1); cf2, mod, evm, snr = frame_features_v2(x, t1, K); w = 1
        if snr < 10:                                                        # low SNR: average the channel estimate
            cf2, mod, evm, snr2 = frame_features_v2(x, t1, K, w_avg=8); w = 8
        d["cf2"] = cf2; FF[k] = d
        INFO[k] = dict(frames=len(t1), symbols=K, modulation=mod, evm=evm, snr_db=snr, detector=det, chan_avg=w, final=True)
    else:
        FF[k] = None; INFO[k] = dict(frames=len(t1), symbols=0, modulation="-", evm=np.nan, snr_db=np.nan, detector=det, chan_avg=1, final=True)
    del x
    if (i + 1) % 20 == 0 or i == len(todo) - 1:
        np.savez(cache, FF=np.array(FF, dtype=object), RMS=np.array(RMS, dtype=object), INFO=np.array(INFO, dtype=object))
if todo: print(f"done in {time.time()-t0:.0f}s, cached to {cache}")
if not os.path.exists(cache): np.savez(cache, FF=np.array(FF, dtype=object), RMS=np.array(RMS, dtype=object), INFO=np.array(INFO, dtype=object))
INFO_T = pd.DataFrame(INFO).T
print("detected modulation:", INFO_T.modulation.value_counts().to_dict(), "| detector:", INFO_T.detector.value_counts().to_dict())
per_d = INFO_T.assign(dist=[k[1] for k in INFO_T.index]).groupby("dist").agg(frames=("frames", "median"))
print("median frames per recording by distance:\n" + per_d.T.to_string())
med = {d: np.median([v for k, v in RMS.items() if k[1] == d]) for d in DIST}
BROKEN = {k for k, v in RMS.items() if v < 0.1 * med[k[1]] or FF.get(k) is None or len(FF[k]["cf"]) < 16}
OK = lambda k: k in FF and k not in BROKEN
nf = pd.Series({k: len(FF[k]["cf"]) for k in FF if FF[k] is not None})
print("recordings skipped:", sorted(BROKEN), "| clean frames per recording: median", int(nf.median()), "min", int(nf.min()))
