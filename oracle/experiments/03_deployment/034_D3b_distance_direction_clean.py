"""D3b. DISTANCE DIRECTION without the failed capture (3123D58, 2 ft, run 1; SNR 0.9 dB)

Stage D3b of the ORACLE authentication pipeline (stage 34 of 82 in run order).
Source: notebook cell(s) 46. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== D3b. DISTANCE DIRECTION without the failed capture (3123D58, 2 ft, run 1; SNR 0.9 dB) =====================
BADK = ("3123D58", 2, 1)
GOOD = lambda ds: [k for k in keys(ds) if tuple(k) != BADK]
ks = GOOD(DIST); RMk = {k: arr(k, rep3).mean(0) for k in ks}
mu_ = np.mean([RMk[k] for k in GOOD(D_GAL)], 0); sd_ = np.std([RMk[k] for k in GOOD(D_GAL)], 0) + 1e-12
Zk = {k: (v - mu_) / sd_ for k, v in RMk.items()}
rmean = {s: np.mean([Zk[k] for k in GOOD(D_GAL) if k[0] == s], 0) for s in SER}
dev = np.stack([Zk[k] - rmean[k[0]] for k in GOOD(D_GAL)]); dvals = np.array([k[1] for k in GOOD(D_GAL)])
U, Sg, Vt = np.linalg.svd(dev - dev.mean(0), full_matrices=False); ddir = Vt[0] * np.sign(np.corrcoef(dev @ Vt[0], dvals)[0, 1] or 1)
B = np.stack(list(rmean.values())); B_ = B - np.outer(B @ ddir, ddir); _, _, Vb = np.linalg.svd(B_ - B_.mean(0), full_matrices=False); idir = Vb[0]
print(f"recordings used: {len(ks)} (failed capture excluded)")
print(f"distance direction explains {Sg[0]**2 / (Sg**2).sum() * 100:.1f} % of within-radio change across gallery distances; "
      f"correlation with distance (gallery) = {np.corrcoef(dev @ ddir, dvals)[0, 1]:.2f}")
print("trait weights of the distance direction: " + ", ".join(f"{NAMES[j]} {ddir[j]:+.2f}" for j in np.argsort(-np.abs(ddir))[:6]))
shift62 = np.median([abs((Zk[k] - rmean[k[0]]) @ ddir) for k in GOOD([62])]) / (np.std(B @ ddir) + 1e-12)
print(f"62 ft recordings move along the distance direction by {shift62:.1f}x the spread of the radios along that same direction")
fig, ax = plt.subplots(figsize=(8, 5.5)); cm = plt.get_cmap("viridis"); dl = sorted(set(k[1] for k in ks))
hl = {"3123D58": "o", "3123D79": "s", "3123EFE": "^", "3123D7D": "D", "3123D89": "v"}
for k in ks:
    z = Zk[k]; c_ = cm(dl.index(k[1]) / max(1, len(dl) - 1)); mk_ = hl.get(k[0], ".")
    ax.scatter(z @ ddir, z @ idir, color=c_, marker=mk_, s=40 if k[0] in hl else 12, edgecolors="k" if k[0] in hl else "none", linewidths=0.4)
for s_, m_ in hl.items(): ax.scatter([], [], marker=m_, color="w", edgecolors="k", label=s_)
sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(min(dl), max(dl))); fig.colorbar(sm, ax=ax, label="distance (ft)")
ax.set_xlabel("distance direction (within-radio change)"); ax.set_ylabel("main identity direction (between radios)"); ax.legend(fontsize=7, title="look-alike radios")
ax.set_title(f"Each recording: identity vs distance drift ({len(ks)} recordings; one failed capture excluded)"); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(WORK, "D3_distance_direction.png"), dpi=200); plt.show()
