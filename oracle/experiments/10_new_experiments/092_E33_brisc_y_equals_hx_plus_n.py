"""E33. y = H x + n: the REAL ORACLE transmitters sent through REAL measured RIS channels (BRISC)

x = a real ORACLE recording (the radio's real hardware: CFO, IQ, LO leakage, clock, phase noise).
H = a real measured channel from BRISC (Zenodo 10.5281/zenodo.18714621, CC BY 4.0): a 256-element RIS, 9 transmitter
    positions, one RIS state per challenge. 16 adjacent BRISC subcarriers x 312.5 kHz = 5 MHz = exactly ORACLE's band
    (64 bins x 78.125 kHz), so the measured frequency response is placed on ORACLE's bins without stretching it.
    One global scale for every channel, so RIS states keep their real gain differences.
n = white noise, SNR 25 dB for a channel of average strength (stronger RIS states really give a higher SNR).
y is then processed by the SAME 802.11a receiver and the SAME final system as every other experiment.
What is modelled: only how they are combined (y = Hx + n, as the team's RIS emulation) and the attackers' behaviour.
Not real: the carrier (BRISC 5.53 GHz, ORACLE 2.45 GHz) and the fact that both were not recorded together.

(A) FIDELITY: does the fingerprint survive real RIS channels, and which RIS policy keeps it best?
    final system (paper split, all 16 radios, 64 frames), thresholds from the natural 38 ft recordings.
    policies: as recorded (no RIS) | RIS default state | random state | strongest state | flattest state
(B) CHALLENGE-RESPONSE: the verifier secretly changes the RIS state and checks the channel it measures (from the
    802.11a LTF, as the receiver already does) against the channel enrolled for that state, AND checks the fingerprint.
    genuine: radio i at position p_i; enrolled channel per state = average BRISC frames; attempts use LATER BRISC frames.
    attackers: perfect hardware clone at another real position | the same, pre-distorting so that its default-state
    channel looks like p_i | another ORACLE radio at the right position (here the fingerprint must catch it).
    channel thresholds: 1 % genuine rejection, set on attempts that use other BRISC frames than the test attempts.
Development samples only (0-8 M). Needs the raw recordings (not replay) and brisc_s2.npz (brisc/brisc_prepare.py).
"""
assert "MV" in globals(), "run N0 first"
assert not REPLAY, "E33 re-runs the receiver on y = Hx + n, so it needs the raw ORACLE recordings (not the bundle)"
import zlib
B33 = os.environ.get("BRISC_NPZ", "/content/drive/MyDrive/brisc_s2.npz")
assert os.path.exists(B33), f"{B33} not found: make it with  python brisc/brisc_prepare.py --out {B33}"
z33 = np.load(B33); REFB, ATTB = z33["ref"], z33["att"]; NPB, NCB, NAB = ATTB.shape[:3]
c0 = REFB.shape[2] // 4; BLK = slice(c0, c0 + 17)                       # 17 adjacent measured subcarriers = offsets -8..8
REFB, ATTB = REFB[..., BLK], ATTB[..., BLK]
GAIN33 = float(np.sqrt(np.mean(np.abs(REFB) ** 2))); SNR33 = float(os.environ.get("E33_SNR", 25)); FAST33 = os.environ.get("E33_FAST") == "1"
SKIPA33 = os.environ.get("E33_SKIP_A") == "1"; KB33 = np.arange(-32, 32); KU33 = KS[KS != 0]; UB33 = BIN[KS != 0]; SEG = 17 * P0     # one RIS state = 17 frame periods
SEED33 = int(os.environ.get("E33_SEED", 33)); rng33 = np.random.default_rng(SEED33)
def bins33(Hb):
    """17 measured subcarriers -> ORACLE's 64 bins (4 bins per BRISC subcarrier: same Hz, no stretching)"""
    Hb = np.asarray(Hb) / GAIN33; s = np.arange(-8, 9) * 4
    v = np.interp(KB33, s, Hb.real) + 1j * np.interp(KB33, s, Hb.imag); out = np.zeros(64, complex); out[KB33 % 64] = v; return out
def through33(x, Hb, snr=SNR33):
    """y = h * x + n with h the measured channel as 16 taps (a 3.2 us cyclic prefix holds them)"""
    h = np.fft.ifft(bins33(Hb)); h = np.roll(h, 4 - int(np.argmax(np.abs(h))))[:16]
    p = np.mean(np.abs(x) ** 2) * 10 ** (-snr / 10)
    return (np.convolve(x, h)[:len(x)] + np.sqrt(p / 2) * (rng33.standard_normal(len(x)) + 1j * rng33.standard_normal(len(x)))).astype(np.complex64)
def align33(h, ref):
    """remove what never identifies a place: a timing offset (linear phase) and a common phase"""
    r = h * np.conj(ref); sl = np.angle(np.sum(r[1:] * np.conj(r[:-1]))); h = h * np.exp(-1j * sl * KU33)
    return h * np.exp(-1j * np.angle(np.vdot(ref, h)))
def rx33(y):
    """the study's receiver -> per-frame traits, SNR, and the channel it measured (LTF, averaged over the frames)"""
    t1, q = detect_frames(y); t1 = t1[(q > 0.5) & (t1 >= 192)]
    if len(t1) < 0.6 * (len(y) // P0):
        t2, q2 = robust_frames(y); t2 = t2[q2 > 0.2]
        if len(t2) > len(t1): t1 = t2
    if len(t1) < 2: return None, np.nan, None
    sp = int(np.median(np.diff(t1))); K = int(max(8, min(K_MAX, (sp - 320) // 80 - 1))); t1 = t1[t1 + 128 + 80 * max(K, K1) + 80 < len(y)]
    if len(t1) < 2: return None, np.nan, None
    cf2, mod, evm, snr = frame_features_v2(y, t1, K)
    if snr < 10: cf2, mod, evm, snr = frame_features_v2(y, t1, K, w_avg=8)
    n_ = np.arange(64); l1 = y[t1[:, None] + n_]; l2 = y[t1[:, None] + 64 + n_]
    cfo = np.angle(np.sum(l2 * np.conj(l1), 1)) * FS / (2 * np.pi * 64)
    rot = lambda idx: np.exp(-2j * np.pi * cfo[:, None] * (idx - t1[:, None]) / FS)
    Y = (np.fft.fft(l1 * rot(t1[:, None] + n_), axis=1) + np.fft.fft(l2 * rot(t1[:, None] + 64 + n_), axis=1)) / 2
    H = Y[:, UB33] / _L[KS != 0]; Hm = sum(align33(h, H[0]) for h in H) / len(H)
    return cf2, snr, Hm
cmatch33 = lambda h, ref: float(np.abs(np.vdot(ref, align33(h, ref))) / (np.linalg.norm(h) * np.linalg.norm(ref) + 1e-30))
paths33 = {(r.serial, r.dist, r.run): r.path for r in man.itertuples()}
N33 = int(os.environ.get("E33_FRAMES", 64)); gal, val, tst = NSPLITS["paper split"]
m33 = MV([k for k in keys(gal)], N33, k_dirs=3); cal33 = n_calibrate(m33, val, stride=16); TH33, RAD33 = cal33["TH"], cal33["RAD"]
def fp33(cf2, c):
    """final-system decision on one 64-frame window claiming radio c (same scaler, drift removal, thresholds)"""
    if cf2 is None or len(cf2) < N33: return np.nan, False
    Z = m33.sc.transform(cf2[:N33].astype(np.float64).mean(0, keepdims=True)) @ m33.Pp; S, D = m33.score(Z)
    return int(S[0].argmax()), bool(S[0, c] >= TH33 and D[0, c] <= RAD33)
POS33 = {h: i % NPB for i, h in enumerate(SER)}                          # where each radio stands (2 radios share some places)
default33 = 0
strong33 = {p: int(np.argmax(np.mean(np.abs(REFB[p]) ** 2, 1))) for p in range(NPB)}
flat33 = {p: int(np.argmin(np.std(np.abs(REFB[p]), 1) / np.mean(np.abs(REFB[p]), 1))) for p in range(NPB)}
def later33(p, s, half):
    """one LATER measured frame of position p, RIS state s (half 0: calibration, half 1: test)"""
    ok = [k for k in range(NAB) if np.isfinite(ATTB[p, s, k]).all() and k % 2 == half]
    return ATTB[p, s, rng33.choice(ok)] if ok else REFB[p, s]

# ---------------- (A) FIDELITY ----------------
dA = [20, 44] if FAST33 else list(tst); fid = []
for k in tqdm([] if SKIPA33 else [k for k in keys(dA, (1,))], desc="E33 (A) fidelity through measured RIS channels"):
    x = read(paths33[k]); c = S2I[k[0]]; p = POS33[k[0]]
    for w in range(int(os.environ.get("E33_WIN", 2))):
        st = int(rng33.integers(0, len(x) - (N33 + 5) * P0)); seg = x[st: st + (N33 + 5) * P0]
        pol = {"as recorded (no RIS)": None, "RIS default state": default33, "RIS random state": int(rng33.integers(NCB)),
               "RIS strongest state": strong33[p], "RIS flattest state": flat33[p]}
        for name, s in pol.items():
            y = seg if s is None else through33(seg, later33(p, s, 1)); cf2, snr, _ = rx33(y)
            if cf2 is None or len(cf2) < N33: continue
            Z = m33.sc.transform(cf2[:N33].astype(np.float64).mean(0, keepdims=True)) @ m33.Pp; S, D = m33.score(Z)
            acc = (S[0] >= TH33) & (D[0] <= RAD33)
            fid.append(dict(policy=name, snr_db=snr, identified=S[0].argmax() == c, GAR=acc[c], FAR=np.delete(acc, c).mean()))
    Zc = m33.project(k, stride=N33)                                       # sanity row: the SAVED traits of the same recording
    if len(Zc):
        S, D = m33.score(Zc); acc = (S >= TH33) & (D <= RAD33)
        for i_ in range(len(Zc)): fid.append(dict(policy="saved traits (your pipeline), no RIS", snr_db=np.nan, identified=S[i_].argmax() == c,
                                                 GAR=acc[i_, c], FAR=np.delete(acc[i_], c).mean()))
    del x
if fid:
  FID = pd.DataFrame(fid).groupby("policy", sort=False).agg(windows=("GAR", "size"), median_snr_db=("snr_db", "median"),
      identification=("identified", "mean"), GAR=("GAR", "mean"), FAR_any_other_radio=("FAR", "mean"))
  for col in ["identification", "GAR", "FAR_any_other_radio"]: FID[col] *= 100
  print(f"=== E33 (A) real ORACLE radios through REAL measured RIS channels (y = Hx + n), final system, {N33} frames (%) ===")
  print(FID.round(2).to_string()); FID.to_csv(os.path.join(N_OUT, "E33_fidelity.csv"))

# ---------------- (B) CHALLENGE-RESPONSE ----------------
POOL33 = [default33] + list(rng33.choice(np.arange(1, NCB), min(24 if FAST33 else 48, NCB - 1), replace=False))
dB = 20; RECB = {h: read(paths33[(h, dB, 1)]) for h in SER if (h, dB, 1) in paths33}
SEGA = (int(np.ceil(N33 / 5)) + 4) * P0                                 # 5 receptions per attempt carry N33 frames together
def piece33(h, L=SEG):
    x = RECB[h]; st = int(rng33.integers(0, len(x) - L)); return x[st: st + L]
ENR33 = {}                                                               # enrolled channel of each radio in each pool state
for h in tqdm(list(RECB), desc="E33 (B) enrolling channels"):
    for s in POOL33:
        _, _, Hm = rx33(through33(piece33(h), REFB[POS33[h], s])); ENR33[(h, s)] = Hm
def attempt33(claim, src_radio, src_pos, half, pre=False):
    """5 receptions: default state + 4 secret states; returns fingerprint verdict and every channel score"""
    p = POS33[claim]; sec = list(rng33.choice(POOL33[1:], 4, replace=False)); cf, Hs = [], {}
    P = (REFB[p, default33] * np.conj(REFB[src_pos, default33]) / (np.abs(REFB[src_pos, default33]) ** 2 + 0.01 * GAIN33 ** 2)) if pre else 1.0
    for s in [default33] + sec:
        cf2, _, Hm = rx33(through33(piece33(src_radio, SEGA), later33(src_pos, s, half) * P))
        if cf2 is None or Hm is None or ENR33.get((claim, s)) is None: return None
        cf.append(cf2); Hs[s] = Hm
    _, fp_ok = fp33(np.concatenate(cf), S2I[claim]); E = lambda s: ENR33[(claim, s)]
    sc = {s: cmatch33(Hs[s], E(s)) for s in Hs}
    dif = lambda a, b: cmatch33(align33(Hs[a], E(a)) - align33(Hs[b], E(b)), E(a) - E(b))
    return dict(fp=fp_ok, static=sc[default33], s1=sc[sec[0]], s2=min(sc[s] for s in sec[:2]), s4=min(sc[s] for s in sec),
                d2=min(dif(sec[0], sec[1]), dif(sec[2], sec[3])))
NG, NA_ = (4, 3) if FAST33 else (8, 4); rows = []
for h in tqdm(list(RECB), desc="E33 (B) attempts"):
    p = POS33[h]; others = [q for q in range(NPB) if q != p]; impost = [o for o in RECB if o != h]
    for half in (0, 1):
        for _ in range(NG): rows.append(dict(kind="genuine", half=half, **(attempt33(h, h, p, half) or {})))
    for _ in range(NA_):
        q = int(rng33.choice(others))
        rows.append(dict(kind="clone, other place", half=1, **(attempt33(h, h, q, 1) or {})))
        rows.append(dict(kind="clone, other place, pre-distorting", half=1, **(attempt33(h, h, q, 1, pre=True) or {})))
        rows.append(dict(kind="other radio, right place", half=1, **(attempt33(h, str(rng33.choice(impost)), p, 1) or {})))
        lk = SER[TWIN[S2I[h]]]                                           # its closest-CFO look-alike, standing at its own place
        rows.append(dict(kind="look-alike radio, its own place", half=1, **(attempt33(h, lk, POS33[lk], 1) or {})))
for a_, b_ in [("3123D58", "3123D79"), ("3123D79", "3123D58")]:         # the pair no single trait separates (E29)
    if a_ in RECB and b_ in RECB:
        for _ in range(3 * NA_): rows.append(dict(kind="twin 3123D58/3123D79, its own place", half=1, **(attempt33(a_, b_, POS33[b_], 1) or {})))
AT = pd.DataFrame(rows).dropna(); CH = {"static (default state)": "static", "1 secret state": "s1", "2 secret states": "s2",
                                      "4 secret states": "s4", "differential, 2 secret pairs": "d2"}
thr = {c: float(AT[(AT.kind == "genuine") & (AT.half == 0)][c].quantile(0.01)) for c in CH.values()}
T = AT[AT.half == 1]; out = []
for name, c in [("fingerprint only", None)] + list(CH.items()):
    ok = T.fp.astype(bool) & (True if c is None else (T[c] >= thr[c]))
    out.append(dict(check=name if c is None else "fingerprint + " + name, **{kd: 100 * ok[T.kind == kd].mean() for kd in T.kind.unique()}))
E33B = pd.DataFrame(out).set_index("check")
print(f"\n=== E33 (B) challenge-response on REAL radios x REAL measured RIS channels: accepted (%) | {len(RECB)} radios, "
      f"{NPB} positions, {len(POOL33)} RIS states, attempts at {dB} ft ===")
print(f"frames per decision: {N33} | seed {SEED33} | twin pair at positions {POS33.get('3123D58')} and {POS33.get('3123D79')}")
print(E33B.round(2).to_string()); E33B.to_csv(os.path.join(N_OUT, "E33_challenge_response.csv" if SEED33 == 33 else f"E33_challenge_response_seed{SEED33}.csv"))
print("measured: radios (ORACLE), channels and RIS (BRISC). modelled: y = Hx + n and the attackers. carriers differ (2.45 vs 5.53 GHz).")
del RECB
