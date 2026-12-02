"""Z1. PROCESS THE NEVER-SEEN PART OF THE RECORDINGS (samples 8 M – 20 M) FOR AN UNTOUCHED FINAL TEST

Stage Z1 of the ORACLE authentication pipeline (stage 59 of 82 in run order).
Source: notebook cell(s) 88. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== Z1. PROCESS THE NEVER-SEEN PART OF THE RECORDINGS (samples 8 M – 20 M) FOR AN UNTOUCHED FINAL TEST =====================
# Every experiment so far used only the FIRST 8 M samples of each recording. Here the SAME receiver (sections 1-5, unchanged) extracts
# the traits from samples 8 M – 20 M of every recording at a TEST distance of either split. These samples were never processed, looked at,
# or used to choose anything. Enrollment and validation stay exactly as before (first 8 M). ~1.5-2.5 h, resumable (saves every 20 recordings).
N_START, N_LEN = 8_000_000, 12_000_000
assert decide.__code__.co_argcount == 2, "the receiver's decide() was overwritten (A5 cell) -> run the 'restore the receiver's symbol-decision function' cell first"
ucache = os.path.join(WORK, f"frame_features_UNTOUCHED_{N_START}_{N_START + N_LEN}_{K_MAX}.npz")
FF_B, INFO_B = {}, {}
if os.path.exists(ucache): z = np.load(ucache, allow_pickle=True); FF_B, INFO_B = z["FF"].item(), z["INFO"].item(); print("resuming:", len(FF_B), "recordings already done")
TEST_DISTS = sorted({8, 20, 32, 44, 56} | {14, 20, 38, 50, 56})          # test distances of the paper split and the confirmation split
todo = [r for r in man.itertuples() if r.dist in TEST_DISTS and (r.serial, r.dist, r.run) not in FF_B]
for i, r in enumerate(tqdm(todo, desc="untouched samples 8M-20M")):
    k = (r.serial, r.dist, r.run)
    x = np.asarray(np.memmap(r.path, dtype=np.complex128, mode="r")[N_START:N_START + N_LEN]).astype(np.complex64)
    t1, q = detect_frames(x); t1 = t1[(q > 0.5) & (t1 >= 192)]
    if len(t1) < 0.6 * (len(x) // P0):
        t2, q2 = robust_frames(x); t2 = t2[q2 > 0.2]
        if len(t2) > len(t1): t1 = t2
    if len(t1) >= 2:
        sp = int(np.median(np.diff(t1))); K = int(max(8, min(K_MAX, (sp - 320) // 80 - 1))); t1 = t1[t1 + 128 + 80 * max(K, K1) + 80 < len(x)]
        d = frame_features(x, t1); cf2, mod, evm, snr = frame_features_v2(x, t1, K)
        if snr < 10: cf2, mod, evm, snr = frame_features_v2(x, t1, K, w_avg=8)
        d["cf2"] = cf2; FF_B[k] = d; INFO_B[k] = dict(frames=len(t1), snr_db=snr)
    else:
        FF_B[k] = None; INFO_B[k] = dict(frames=len(t1), snr_db=np.nan)
    del x
    if (i + 1) % 20 == 0 or i == len(todo) - 1: np.savez(ucache, FF=np.array(FF_B, dtype=object), INFO=np.array(INFO_B, dtype=object))
ok = [k for k, v in FF_B.items() if v is not None and len(v["cf2"]) >= 16]
print(f"untouched recordings ready: {len(ok)} of {len(FF_B)} | median packets per recording: {int(np.median([len(FF_B[k]['cf2']) for k in ok]))}")
dsnr = [abs(INFO_B[k]["snr_db"] - INFO[k]["snr_db"]) for k in ok if k in INFO and np.isfinite(INFO[k]["snr_db"])]
print(f"sanity: median |SNR(untouched part) - SNR(first 8 M)| = {np.median(dsnr):.2f} dB (small = same radio, same conditions)")
