"""IEEE 802.11a preamble, Schmidl-Cox frame detector and the frame check on real recordings

Stage receiver of the ORACLE authentication pipeline (stage 2 of 82 in run order).
Source: notebook cell(s) 3. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ---- standard 802.11a training sequences (IEEE 802.11-2016, 17.3.3), subcarriers -26..26 ----
_S = np.sqrt(13 / 6) * np.array([0, 0, 1+1j, 0, 0, 0, -1-1j, 0, 0, 0, 1+1j, 0, 0, 0, -1-1j, 0, 0, 0, -1-1j, 0, 0, 0, 1+1j, 0, 0, 0, 0,
                                 0, 0, 0, -1-1j, 0, 0, 0, -1-1j, 0, 0, 0, 1+1j, 0, 0, 0, 1+1j, 0, 0, 0, 1+1j, 0, 0, 0, 1+1j, 0, 0])
_L = np.array([1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 0,
               1, -1, -1, 1, 1, -1, 1, -1, 1, -1, -1, -1, -1, -1, 1, 1, -1, -1, 1, -1, 1, -1, 1, 1, 1, 1], float)
KS = np.arange(-26, 27); BIN = KS % 64
def to_bins(v): b = np.zeros(64, complex); b[BIN] = v; return b
LBINS = to_bins(_L); LTF_T = np.fft.ifft(LBINS); STF_T = np.fft.ifft(to_bins(_S))
USED = np.array([k for k in KS if k != 0]); PIL = np.array([-21, -7, 7, 21]); PREF = np.array([1, 1, 1, -1])
DATA = np.array([k for k in USED if k not in PIL]); POSD = np.array([k for k in DATA if k > 0])
assert len(USED) == 52 and len(DATA) == 48

def detect_frames(x, thr=0.8, min_run=40, min_gap=400):
    """Schmidl-Cox lag-16 metric -> STF plateaus -> exact LTF alignment. returns LTF start index per frame and its quality."""
    p = x[16:] * np.conj(x[:-16]); e = np.abs(x[16:]) ** 2; W = 48
    cp = np.r_[0, np.cumsum(p)]; ce = np.r_[0, np.cumsum(e)]
    M = np.abs(cp[W:] - cp[:-W]) / (ce[W:] - ce[:-W] + 1e-20)
    a = (M > thr).astype(np.int8); d = np.diff(np.r_[0, a, 0]); st = np.where(d == 1)[0]; en = np.where(d == -1)[0]
    st = st[(en - st) >= min_run]
    keep, last = [], -10 ** 9
    for s in st:
        if s - last >= min_gap: keep.append(s); last = s
    keep = np.array(keep, np.int64); keep = keep[(keep + 260 + 128 + 80 * K_MAX) < len(x)]
    if len(keep) == 0: return keep, np.zeros(0)
    offs = np.arange(150, 261)                                   # expected LTF start = STF start + 192
    idx = keep[:, None, None] + offs[None, :, None] + np.arange(64)[None, None, :]
    seg1, seg2 = x[idx], x[idx + 64]; ref = np.conj(LTF_T) / np.linalg.norm(LTF_T)
    c1 = np.abs(seg1 @ ref) / (np.linalg.norm(seg1, axis=2) + 1e-20); c2 = np.abs(seg2 @ ref) / (np.linalg.norm(seg2, axis=2) + 1e-20)
    best = (c1 + c2).argmax(1); q = np.minimum(c1[np.arange(len(keep)), best], c2[np.arange(len(keep)), best])
    return keep + offs[best], q

# ---- diagnostic on one recording per distance (first radio) ----
if REPLAY:
    DIAG = pd.read_csv(os.path.join(REPRO, "diag.csv")); print("REPLAY: frame check computed on the raw recordings, loaded from the bundle")
    print(DIAG.to_string(index=False))
else:
    diag = []
    for d in DIST:
        r = man[(man.dist == d) & (man.run == 1)].iloc[1]; x = read(r.path)
        t1, q = detect_frames(x); good = q > 0.5; sp = np.diff(t1[good])
        lag = {k: float(np.abs(np.mean(x[k:200000] * np.conj(x[:200000 - k]))) / np.mean(np.abs(x[:200000]) ** 2)) for k in [16, 32, 64, 80]}
        diag.append(dict(recording=f"{r.serial}_{d}ft_run1", frames_found=len(t1), good_ltf=int(good.sum()), median_LTF_match=float(np.median(q)) if len(q) else np.nan,
                         median_frame_spacing=float(np.median(sp)) if len(sp) else np.nan, **{f"autocorr_lag{k}": round(v, 3) for k, v in lag.items()}))
    DIAG = pd.DataFrame(diag); print(DIAG.to_string(index=False))
FRAMES_OK = bool((DIAG.good_ltf >= 50).mean() >= 0.8)
print("\nFrames with a clean LTF found in >= 80 % of the checked recordings:", FRAMES_OK)
assert FRAMES_OK, ("The 802.11a preamble could not be found reliably in these recordings, so the channel cannot be estimated "
                   "from it. Stop here: report this, and send the table above.")
