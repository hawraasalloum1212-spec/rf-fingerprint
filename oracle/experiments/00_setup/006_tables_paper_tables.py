"""Paper tables: one configuration per scenario, chosen on 38 ft only

Stage tables of the ORACLE authentication pipeline (stage 6 of 82 in run order).
Source: notebook cell(s) 11. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
CHOSEN, rows = {}, []
for sc_, name in SCEN.items():
    sub = RES[(RES.scenario == sc_) & RES.representation.isin(CANDIDATES)].sort_values(["val_acc", "frames"], ascending=[False, True])
    r = sub.iloc[0]; CHOSEN[sc_] = (r.representation, r.classifier, int(r.frames))
    rows.append(dict(scenario=f"{sc_} {name}", representation=r.representation, classifier=r.classifier, frames=int(r.frames),
                     **{k: r[k] for k in ["acc", "acc_lo", "acc_hi", "prec", "rec", "f1", "auc", "eer", "GAR", "FAR", "FAR_twin", "decisions"]}))

# S3b: 62 ft never enrolled (gallery without 62 ft), same configuration as chosen for S3
rep, kind, n = CHOSEN["S3"]; gal_b = [d for d in D_GAL if d != 62]
yv, Sv, _ = scores_for("S3", D_VAL, rep, kind, n, gal=gal_b); yt, St, Rt = scores_for("S3", [62], rep, kind, n, gal=gal_b)
rows.append(dict(scenario="S3b 62 ft, never enrolled", representation=rep, classifier=kind, frames=n, **{k: v for k, v in metrics(yt, St, Rt, eer_tau(yv, Sv)).items()}))
PAPER = pd.DataFrame(rows).set_index("scenario")
pct = ["acc", "acc_lo", "acc_hi", "prec", "rec", "f1", "auc", "eer", "GAR", "FAR", "FAR_twin"]
show = PAPER.copy(); show[pct] = (show[pct] * 100).round(2)
show.insert(4, "acc 95% CI", [f"{a:.1f}-{b:.1f}" for a, b in zip(show.acc_lo, show.acc_hi)]); show = show.drop(columns=["acc_lo", "acc_hi"])
print("=== PAPER TABLE: our method, TEST data (%), every choice and threshold from 38 ft ===\n" + show.to_string())
show.to_csv(os.path.join(WORK, "paper_table.csv"))

T = []
for sc_ in ["S1", "S2", "S3"]:
    r = PAPER.loc[[i for i in PAPER.index if i.startswith(sc_ + " ")][0]]
    for k in ["acc", "prec", "rec", "f1", "auc"]: T.append((sc_, k, r[k] * 100, "≥ 90", r[k] * 100 >= 90))
    for k in ["eer", "FAR"]: T.append((sc_, k, r[k] * 100, "≤ 10", r[k] * 100 <= 10))
    T.append((sc_, "FAR_twin (hardest attacker)", r["FAR_twin"] * 100, "≤ 10", r["FAR_twin"] * 100 <= 10))
T = pd.DataFrame(T, columns=["scenario", "metric", "value", "target", "meets"]); T["value"] = T.value.round(2)
print("\n=== TARGET CHECK ===\n" + T.to_string(index=False))
for sc_ in ["S1", "S2", "S3"]:
    m = T[(T.scenario == sc_) & ~T.metric.str.startswith("FAR_twin")].meets
    print(f"{sc_}: {int(m.sum())}/{len(m)} main targets met" + (" -> SOLVED" if m.all() else ""))

print("\n=== COMPARISON WITH THE ORACLE CNN (accuracy, %) ===")
print(pd.DataFrame({"ORACLE CNN (your reproduction run)": [94.93, 28.86, 6.25],
                    "our method (this notebook)": [round(PAPER.iloc[i].acc * 100, 2) for i in range(3)]},
                   index=["S1 same recording", "S2 new recording", "S3 never-enrolled distance"]).to_string())
print("note: the CNN numbers come from ORACLE_Reproduction (R1, R2, R3); its split details differ slightly (R2 uses all distances,"
      " R3 one held-out distance set), so the comparison is per scenario, not per identical trial list.")

# per-distance accuracy for S3 (and 62 ft)
rep, kind, n = CHOSEN["S3"]; yt, St, Rt = scores_for("S3", D_TEST, rep, kind, n, gal=D_GAL)
dd = np.array([int(r.split("|")[1]) for r in Rt]); ok = St.argmax(1) == yt
pdist = {d: ok[dd == d].mean() * 100 for d in D_TEST}; y62, S62, R62 = scores_for("S3", [62], rep, kind, n, gal=gal_b); pdist[62] = (S62.argmax(1) == y62).mean() * 100
print("\nS3 accuracy per never-enrolled distance (%):", {d: round(v, 1) for d, v in pdist.items()})
pr = pd.Series({s: ok[yt == S2I[s]].mean() * 100 for s in SER}).round(1)
print("S3 accuracy per radio (%):\n" + pr.to_string())

fig, ax = plt.subplots(1, 3, figsize=(18, 4.6))
for sc_, name in SCEN.items():
    rep, kind, _ = CHOSEN[sc_]; s = RES[(RES.scenario == sc_) & (RES.representation == rep) & (RES.classifier == kind)]
    ax[0].plot(s.frames, s.acc * 100, "o-", label=f"{sc_} {name}")
ax[0].axhline(90, ls="--", c="gray"); ax[0].set_xscale("log", base=2); ax[0].set_xticks(NS); ax[0].set_xticklabels(NS)
ax[0].set_xlabel("frames per decision"); ax[0].set_ylabel("accuracy (%)"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3); ax[0].set_title("accuracy vs observation length")
s3 = RES[(RES.scenario == "S3") & (RES.classifier == CHOSEN["S3"][1])]
for rep in REPS:
    s = s3[s3.representation == rep]; ax[1].plot(s.frames, s.acc * 100, "o-", label=rep)
ax[1].axhline(90, ls="--", c="gray"); ax[1].set_xscale("log", base=2); ax[1].set_xticks(NS); ax[1].set_xticklabels(NS)
ax[1].set_xlabel("frames per decision"); ax[1].legend(fontsize=7); ax[1].grid(alpha=.3); ax[1].set_title("S3: what each representation contributes")
ax[2].bar([str(d) for d in pdist], list(pdist.values())); ax[2].axhline(90, ls="--", c="gray"); ax[2].set_ylim(0, 100)
ax[2].set_xlabel("never-enrolled distance (ft)"); ax[2].set_ylabel("accuracy (%)"); ax[2].set_title("S3 per distance (62 ft = S3b)")
plt.tight_layout(); plt.savefig(os.path.join(WORK, "paper_figures.png"), dpi=200); plt.show()
print("all tables and figures saved in", WORK)
