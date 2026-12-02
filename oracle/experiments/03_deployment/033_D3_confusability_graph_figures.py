"""D3. FIGURES: CONFUSABILITY GRAPH of the 16 radios + the DISTANCE DIRECTION in trait space

Stage D3 of the ORACLE authentication pipeline (stage 33 of 82 in run order).
Source: notebook cell(s) 45. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== D3. FIGURES: CONFUSABILITY GRAPH of the 16 radios + the DISTANCE DIRECTION in trait space =====================
assert "ev" in globals(), "run P0 first"
import matplotlib.pyplot as plt, warnings
from sklearn.manifold import MDS
warnings.filterwarnings("ignore", category=FutureWarning)
rep3, _, n3 = cfg("S3")
# ---- (a) confusability graph: edge = how strongly two radios are mistaken for each other (mean claim score, both directions, S3 test) ----
yt, St, Rt = scores_m(BASE, "S3", D_TEST); tau1 = TAUS[(BASE["name"], "S3", "1 % val FAR")]
M = np.zeros((len(SER), len(SER))); ACC, ATT = pair_counts(yt, St >= tau1)
for a in range(len(SER)):
    for c in range(len(SER)):
        if a != c and (yt == a).any(): M[a, c] = St[yt == a, c].mean()
W = np.maximum(M, M.T); E = sorted([(W[a, c], a, c) for a in range(len(SER)) for c in range(a + 1, len(SER))], reverse=True)[:14]
RM_ = np.stack([np.mean([arr(k, rep3).mean(0) for k in keys(D_GAL) if k[0] == s], 0) for s in SER]); Z_ = (RM_ - RM_.mean(0)) / (RM_.std(0) + 1e-12)
D_ = np.linalg.norm(Z_[:, None] - Z_[None], axis=2); pos = MDS(n_components=2, dissimilarity="precomputed", random_state=0).fit_transform(D_)
fig, ax = plt.subplots(figsize=(7, 6))
for w, a, c in E:
    acc_ = ACC[a, c] + ACC[c, a]
    ax.plot(*zip(pos[a], pos[c]), "-", color="crimson" if acc_ > 0 else "0.6", lw=1 + 8 * w / E[0][0], alpha=0.8, zorder=1)
ax.scatter(pos[:, 0], pos[:, 1], s=260, c="white", edgecolors="k", zorder=2)
for s_, (x_, y_) in zip(SER, pos): ax.annotate(s_[-4:], (x_, y_), ha="center", va="center", fontsize=8, zorder=3)
ax.set_title("Confusability graph (S3 test): thicker = more confusable; red = impostor accepted at 1 % FAR"); ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout(); plt.savefig(os.path.join(WORK, "D3_confusability_graph.png"), dpi=200); plt.show()
print("strongest confusable pairs (mean claim score both ways | accepted attempts at 1 % FAR, a->c + c->a):")
for w, a, c in E[:8]: print(f"  {SER[a]} <-> {SER[c]}: {w:.3f} | {ACC[a, c]}+{ACC[c, a]} of {ATT[a]}+{ATT[c]}")
# ---- (b) distance direction: the main way a radio's traits change with distance (from the gallery, all radios pooled) ----
GOOD = lambda ds: [k for k in keys(ds) if tuple(k) != ("3123D58", 2, 1)]
ks = keys(DIST); RMk = {k: arr(k, rep3).mean(0) for k in ks}; mu_ = np.mean([RMk[k] for k in keys(D_GAL)], 0); sd_ = np.std([RMk[k] for k in keys(D_GAL)], 0) + 1e-12
Zk = {k: (v - mu_) / sd_ for k, v in RMk.items()}
rmean = {s: np.mean([Zk[k] for k in keys(D_GAL) if k[0] == s], 0) for s in SER}
dev = np.stack([Zk[k] - rmean[k[0]] for k in keys(D_GAL)]); dvals = np.array([k[1] for k in keys(D_GAL)])
U, Sg, Vt = np.linalg.svd(dev - dev.mean(0), full_matrices=False); ddir = Vt[0] * np.sign(np.corrcoef(dev @ Vt[0], dvals)[0, 1] or 1)
B = np.stack(list(rmean.values())); B_ = B - np.outer(B @ ddir, ddir); _, _, Vb = np.linalg.svd(B_ - B_.mean(0), full_matrices=False); idir = Vb[0]
print(f"\ndistance direction explains {Sg[0]**2 / (Sg**2).sum() * 100:.1f} % of within-radio change across gallery distances; "
      f"correlation with distance (gallery) = {np.corrcoef(dev @ ddir, dvals)[0, 1]:.2f}")
print("trait weights of the distance direction: " + ", ".join(f"{NAMES[j]} {ddir[j]:+.2f}" for j in np.argsort(-np.abs(ddir))[:6]))
spread = np.std(B @ idir)
shift62 = np.median([abs((Zk[k] - rmean[k[0]]) @ ddir) for k in keys([62])]) / (np.std(B @ ddir) + 1e-12)
print(f"62 ft recordings move along the distance direction by {shift62:.1f}x the spread of the radios along that same direction")
fig, ax = plt.subplots(figsize=(8, 5.5)); cm = plt.get_cmap("viridis"); dl = sorted(set(k[1] for k in ks))
hl = {"3123D58": "o", "3123D79": "s", "3123EFE": "^", "3123D7D": "D", "3123D89": "v"}
for k in ks:
    z = Zk[k]; c_ = cm(dl.index(k[1]) / max(1, len(dl) - 1)); mk_ = hl.get(k[0], ".")
    ax.scatter(z @ ddir, z @ idir, color=c_, marker=mk_, s=40 if k[0] in hl else 12, edgecolors="k" if k[0] in hl else "none", linewidths=0.4)
for s_, m_ in hl.items(): ax.scatter([], [], marker=m_, color="w", edgecolors="k", label=s_)
sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(min(dl), max(dl))); fig.colorbar(sm, ax=ax, label="distance (ft)")
ax.set_xlabel("distance direction (within-radio change)"); ax.set_ylabel("main identity direction (between radios)"); ax.legend(fontsize=7, title="look-alike radios")
ax.set_title("Each recording: identity vs distance drift (all 352 recordings)"); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(WORK, "D3_distance_direction.png"), dpi=200); plt.show()
