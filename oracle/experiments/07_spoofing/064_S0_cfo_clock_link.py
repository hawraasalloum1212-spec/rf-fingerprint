"""S0. ARE CFO AND CLOCK DRIFT LINKED? (same oscillator -> should move together across radios)

Stage S0 of the ORACLE authentication pipeline (stage 64 of 82 in run order).
Source: notebook cell(s) 94. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== S0. ARE CFO AND CLOCK DRIFT LINKED? (same oscillator -> should move together across radios) =====================
from scipy.stats import pearsonr, spearmanr
iC, iD = CF2_NAMES.index("cfo_fine_khz"), CF2_NAMES.index("clock_drift")
rows = []
for k in keys(D_GAL):
    A = FF[k]["cf2"].astype(np.float64)
    if len(A) < 16: continue
    rows.append(dict(radio=k[0], dist=k[1], run=k[2], cfo=np.median(A[:, iC]), drift=np.median(A[:, iD])))
S0 = pd.DataFrame(rows); per = S0.groupby("radio")[["cfo", "drift"]].mean()
r_p, p_p = pearsonr(per.cfo, per.drift); r_s, p_s = spearmanr(per.cfo, per.drift)
slope, icpt = np.polyfit(per.cfo, per.drift, 1); res = per.drift - (slope * per.cfo + icpt)
print(per.round(4).to_string())
print(f"\nacross 16 radios: Pearson r = {r_p:.3f} (p = {p_p:.2g}) | Spearman = {r_s:.3f} (p = {p_s:.2g})")
print(f"drift ≈ {slope:.4g} * CFO + {icpt:.4g} | residual spread {res.std():.4g} vs drift spread {per.drift.std():.4g}")
within = S0.groupby("radio")[["cfo", "drift"]].std().mean()
print(f"within-radio spread across recordings: CFO {within.cfo:.4g} kHz, drift {within.drift:.4g}")
print("-> strong |r| (close to 1) = the traits are linked, and a CFO-only spoof would break the link (defense possible).")
