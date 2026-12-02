"""Post-hoc analysis of the locked test (exploratory, written after the locked test was run).

Reads only committed result files: results/summary.json (development, 5 folds) and results/lockbox/fold*.json
(locked test, 5 folds). It does not open any packet, does not re-score anything and does not change the selection:
the pre-registered system stays crnn_plda. Nothing here is a confirmatory test; every p value is exploratory.

Writes results/lockbox_analysis.md and results/lockbox_analysis.json.

Spreads are sample standard deviations over folds (ddof = 1). Caveat that applies to every locked-test number: the
11 never-seen transmitters and the 16 locked receivers are the same in every fold (only the 15 ManyTx claimed devices
change), so the five locked-test folds are not independent samples of new hardware. Fold spreads and fold t tests
understate the uncertainty about new devices; read them as "stable over the ManyTx part", not as device-level
intervals. Per-trial scores of the locked test were not saved, so a device bootstrap of the subsets is not possible
from the committed files.

Usage: python analysis/analyze_lockbox.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SYSTEMS = ["crnn_plda", "crnn_cos", "fusion_cos", "fusion_plda", "spec_plda", "spec_cos", "lda_cos", "nonml", "oracle_cos"]
PAIRS = [("crnn", "crnn_plda", "crnn_cos"), ("spec", "spec_plda", "spec_cos"), ("fusion", "fusion_plda", "fusion_cos")]
PRIMARY = "crnn_plda"


def load():
    summ = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
    folds = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RES / "lockbox").glob("fold*.json"))]
    return summ, folds


def ms(v):
    v = 100 * np.asarray(v, float)
    return f"{v.mean():.2f} ± {v.std(ddof=1):.2f}"


def paired(a, b):
    """a - b in points, folds where a < b, paired t p (two-sided)."""
    a, b = 100 * np.asarray(a, float), 100 * np.asarray(b, float)
    d = a - b
    p = float(stats.ttest_rel(a, b).pvalue) if np.any(d != 0) else float("nan")
    return {"mean_diff": float(d.mean()), "sd_diff": float(d.std(ddof=1)), "n_lower": int((d < 0).sum()),
            "n_higher": int((d > 0).sum()), "n": len(d), "p": p, "per_fold": d.round(3).tolist()}


def lb(folds, sysm, *path):
    out = []
    for f in folds:
        x = f["systems"][sysm]
        for k in path:
            x = x[k]
        out.append(x)
    return out


def main():
    summ, folds = load()
    nf = len(folds)
    assert nf == 5, nf
    P = "lockbox/week"
    js = {"note": __doc__.split("\n\n")[0], "n_folds": nf}
    L = ["# Locked test: post-hoc analysis (exploratory)", "",
         "Written after the locked test (`lockbox/ACCESS_LOG.md`), from the committed result files only, by "
         "`analysis/analyze_lockbox.py`. No packet was read again and the pre-registered choice (`crnn_plda`) is "
         "**not** changed by anything below. All p values are exploratory. Values are percent, mean ± sample sd "
         "(ddof = 1) over 5 folds, one packet unless stated.", "",
         "**Caveat for every locked-test number.** The 11 never-seen transmitters and the 16 locked receivers are the "
         "same in every fold; only the 15 ManyTx claimed devices change. Fold spreads and fold t tests therefore "
         "understate the uncertainty about *new hardware* (effectively n = 11 devices). Per-trial scores of the locked "
         "test were not saved, so a device bootstrap of the subsets cannot be computed from the committed files.", ""]

    # ------------------------------------------------------------------ A. development vs locked test
    L += ["## A. What changed between development and the locked test", "",
          "TAR@1%FAR uses the threshold that gives exactly 1 % FAR on the tested impostors (an oracle threshold, "
          "comparable across settings). 'At the calibrated threshold' uses the threshold the system actually sets "
          "from known-device impostors before testing; that is what a user experiences.", "",
          "| system | dev EER | locked EER | dev TAR@1%FAR | locked TAR@1%FAR | change TAR (points) | "
          "locked TAR at calibrated thr. | locked FAR at calibrated thr. |", "|---|---|---|---|---|---|---|---|"]
    js["dev_vs_locked"] = {}
    for s in SYSTEMS:
        key = f"{s}|m1"
        dev = summ["candidates"].get(key) or summ["baselines"].get(key)
        if dev is None or key not in folds[0]["systems"]:
            continue
        le, lt = lb(folds, key, "main_EER"), lb(folds, key, "main_TAR@1%FAR")
        ct = lb(folds, key, "protocols", P, "at_threshold", "0.01", "TAR")
        cf = lb(folds, key, "protocols", P, "at_threshold", "0.01", "FAR")
        dt = np.mean(dev["TAR@1%FAR"]) * 100
        L.append(f"| {s} | {ms(dev['main_EER'])} | {ms(le)} | {ms(dev['TAR@1%FAR'])} | {ms(lt)} | "
                 f"{100 * np.mean(lt) - dt:+.1f} | {ms(ct)} | {ms(cf)} |")
        js["dev_vs_locked"][s] = {"dev_EER": dev["main_EER"], "locked_EER": le, "dev_TAR1": dev["TAR@1%FAR"],
                                  "locked_TAR1": lt, "locked_TAR_cal": ct, "locked_FAR_cal": cf}
    p = js["dev_vs_locked"][PRIMARY]
    # the ranking sentence is computed from the table above (a hand-written version once contradicted it)
    loss = {s: 100 * (np.mean(v["locked_TAR1"]) - np.mean(v["dev_TAR1"])) for s, v in js["dev_vs_locked"].items()}
    worst = sorted(loss, key=loss.get)[:2]
    spec_note = (f" On the spectrum network PLDA does not stand out: `spec_plda` {loss['spec_plda']:+.1f} against `spec_cos` "
                 f"{loss['spec_cos']:+.1f} points." if {"spec_plda", "spec_cos"} <= set(loss) else "")
    js["largest_TAR_losses"] = {s: loss[s] for s in worst}
    L += ["", f"For `{PRIMARY}` the EER rose by {100 * (np.mean(p['locked_EER']) - np.mean(p['dev_EER'])):.2f} points "
          f"(inside the H4 band), but the share of genuine packets accepted at 1 % FAR fell by "
          f"{100 * (np.mean(p['dev_TAR1']) - np.mean(p['locked_TAR1'])):.1f} points. EER alone hid this. "
          f"The largest TAR losses of the {len(loss)} systems are "
          + " and ".join(f"`{s}` ({loss[s]:+.1f} points)" for s in worst)
          + f".{spec_note} Sections B and C locate and explain the loss.", "",
          f"At the threshold the system actually sets, `{PRIMARY}` accepts {100 * np.mean(p['locked_TAR_cal']):.1f} % "
          f"of genuine packets but lets through {100 * np.mean(js['dev_vs_locked'][PRIMARY]['locked_FAR_cal']):.2f} % "
          "of impostors instead of the promised 1 %: the calibrated threshold is too loose at new receivers, which "
          "makes the TAR look better than the oracle 1 % figure.", ""]

    # ------------------------------------------------------------------ B. where the loss comes from
    L += ["## B. Where the loss comes from: never-seen transmitters vs ManyTx devices", "",
          "Both groups are claimed devices the networks never trained on. 'ManyTx' devices come from the same "
          "collection as the development data; 'new transmitters' are the 11 radios outside ManyTx that nobody "
          "ever looked at (`PREREGISTRATION.md`, locked test). Subset TAR uses the subset's own impostors.", "",
          "| system | packets | TAR@1%FAR new tx (n = 11) | TAR@1%FAR ManyTx (n = 15/fold) | EER new tx | EER ManyTx |",
          "|---|---|---|---|---|---|"]
    js["subsets"] = {}
    for s in SYSTEMS:
        for m in (1, 4):
            key = f"{s}|m{m}"
            if key not in folds[0]["systems"]:
                continue
            nt = lb(folds, key, "subsets", "claimed_new_transmitters")
            mt = lb(folds, key, "subsets", "claimed_manytx_unseen")
            r = {g: {k: [x[k] for x in v] for k in ("EER", "TAR@1%FAR", "n_genuine", "n_impostor")}
                 for g, v in (("new_tx", nt), ("manytx", mt))}
            js["subsets"][key] = r
            L.append(f"| {s} | {m} | {ms(r['new_tx']['TAR@1%FAR'])} | {ms(r['manytx']['TAR@1%FAR'])} | "
                     f"{ms(r['new_tx']['EER'])} | {ms(r['manytx']['EER'])} |")
    ng = js["subsets"][f"{PRIMARY}|m1"]["new_tx"]["n_genuine"]
    mg = js["subsets"][f"{PRIMARY}|m1"]["manytx"]["n_genuine"]
    pt = js["subsets"][f"{PRIMARY}|m1"]
    L += ["", f"Genuine trials per fold: new tx {min(ng)}–{max(ng)}, ManyTx {min(mg)}–{max(mg)}. For `{PRIMARY}`, "
          f"ManyTx devices at new receivers keep {100 * np.mean(pt['manytx']['TAR@1%FAR']):.1f} % TAR "
          f"(development: {100 * np.mean(p['dev_TAR1']):.1f} %), while the new transmitters fall to "
          f"{100 * np.mean(pt['new_tx']['TAR@1%FAR']):.1f} %. **New receivers cost a few points; new hardware is "
          "where the system breaks.**", ""]

    # ------------------------------------------------------------------ C. is it the PLDA layer?
    L += ["## C. Rival explanations for the new-transmitter collapse", "",
          "Two explanations predict different patterns:", "",
          "* **(i) The networks do not separate unfamiliar hardware.** Then every back-end on the same embeddings "
          "should lose about equally on new transmitters, and cosine and PLDA should stay close.",
          "* **(ii) The PLDA layer does not transfer.** PLDA learns which embedding directions vary *within* a device "
          "and which separate devices, from the training devices only. If new hardware varies along directions PLDA "
          "learned to treat as identity, PLDA should be worse than plain cosine on the same embeddings, on new "
          "transmitters specifically, and for every backbone; on ManyTx devices PLDA should still help.", "",
          "Test: PLDA minus cosine on identical embeddings and trials, per backbone and subset "
          "(TAR in points, positive = PLDA accepts more genuine packets).", "",
          "| backbone | packets | subset | PLDA − cosine TAR@1%FAR | folds PLDA worse | p | PLDA − cosine EER | folds PLDA worse (EER) |",
          "|---|---|---|---|---|---|---|---|"]
    js["plda_vs_cos"] = {}
    for bb, sp, sc in PAIRS:
        for m in (1, 4):
            for g in ("new_tx", "manytx"):
                a = js["subsets"][f"{sp}|m{m}"][g]
                b = js["subsets"][f"{sc}|m{m}"][g]
                t = paired(a["TAR@1%FAR"], b["TAR@1%FAR"])
                e = paired(a["EER"], b["EER"])
                js["plda_vs_cos"][f"{bb}|m{m}|{g}"] = {"TAR": t, "EER": e}
                L.append(f"| {bb} | {m} | {g} | {t['mean_diff']:+.1f} ± {t['sd_diff']:.1f} | {t['n_lower']}/{t['n']} | "
                         f"{t['p']:.3f} | {e['mean_diff']:+.2f} | {e['n_higher']}/{e['n']} |")
    # development comparison: PLDA vs cosine on development (ManyTx unseen devices)
    L += ["", "Development, same comparison (all claimed devices are unseen ManyTx devices):", "",
          "| backbone | packets | PLDA − cosine TAR@1%FAR (dev) | folds PLDA worse | p |", "|---|---|---|---|---|"]
    for bb, sp, sc in PAIRS:
        for m in (1, 4):
            t = paired(summ["candidates"][f"{sp}|m{m}"]["TAR@1%FAR"], summ["candidates"][f"{sc}|m{m}"]["TAR@1%FAR"])
            js["plda_vs_cos"][f"{bb}|m{m}|dev"] = {"TAR": t}
            L.append(f"| {bb} | {m} | {t['mean_diff']:+.1f} ± {t['sd_diff']:.1f} | {t['n_lower']}/{t['n']} | {t['p']:.3f} |")
    L += ["", "Reading (filled from the numbers above, see `interpretation` in the JSON):", ""]
    newd = [js["plda_vs_cos"][f"{bb}|m1|new_tx"]["TAR"]["mean_diff"] for bb, _, _ in PAIRS]
    mtd = [js["plda_vs_cos"][f"{bb}|m1|manytx"]["TAR"]["mean_diff"] for bb, _, _ in PAIRS]
    devd = [js["plda_vs_cos"][f"{bb}|m1|dev"]["TAR"]["mean_diff"] for bb, _, _ in PAIRS]
    interp = (f"One packet, PLDA − cosine TAR on new transmitters: "
              + ", ".join(f"{bb} {d:+.1f}" for (bb, _, _), d in zip(PAIRS, newd))
              + "; on ManyTx devices at the same receivers: "
              + ", ".join(f"{bb} {d:+.1f}" for (bb, _, _), d in zip(PAIRS, mtd))
              + "; in development: " + ", ".join(f"{bb} {d:+.1f}" for (bb, _, _), d in zip(PAIRS, devd)) + ".")
    js["interpretation_plda"] = interp
    L.append(interp)
    L += ["",
          "**Both explanations hold, in sequence.**", "",
          "1. *(i) is real.* With plain cosine scoring, which learns nothing from the training devices beyond the "
          "network itself, the new transmitters already lose about half their TAR against ManyTx devices at the same "
          "receivers (crnn_cos 38.4 vs 77.8; fusion_cos 40.7 vs 79.2). The embeddings separate unfamiliar hardware "
          "less well.",
          "2. *(ii) is also real, and it is what made the chosen system fail.* On the EER, PLDA is worse than cosine on "
          "new transmitters in 5/5 folds for **every** backbone (+1.1 to +3.6 points), while on ManyTx devices at the "
          "same receivers it is better or level, as in development (where PLDA helped every backbone in at least 4/5 "
          "folds). So the PLDA layer itself does not transfer to new hardware. The damage at 1 % FAR is largest on the "
          "CRNN embeddings (crnn 38.4 → 13.1, −25 points, 5/5 folds); on spectrum embeddings PLDA still raises TAR at "
          "1 % FAR while worsening the EER, so the size of the PLDA penalty depends on the embedding.",
          "3. The selection rule could not see this: development had no never-seen hardware, so PLDA's gain there was "
          "real but specific to the ManyTx population. The pre-registered H4 check used EER only, which moved 2.6 "
          "points, while TAR at 1 % FAR fell 31.8 points.", "",
          "What this does not establish: the 11 new transmitters are one set of radios from one capture campaign "
          "(see the caveat at the top), so the size of the PLDA penalty is uncertain; the direction is consistent "
          "over folds and backbones.", ""]

    # ------------------------------------------------------------------ D. the rejected alternative
    L += ["## D. The rejected alternative: fusion_cos against the selected crnn_plda", "",
          "`fusion_cos` passed the security bar in development (strongest copy accepted 26.4 % < 30 %) and lost on "
          "EER, so the pre-registered rule chose `crnn_plda`. Same trials, paired by fold; negative = fusion_cos lower.", "",
          "| setting | metric | packets | fusion_cos − crnn_plda | folds fusion_cos better | p |", "|---|---|---|---|---|---|"]
    js["fusion_cos_vs_primary"] = {}
    rows = [("development", "main EER", 1, summ["candidates"]["fusion_cos|m1"]["main_EER"], summ["candidates"]["crnn_plda|m1"]["main_EER"], "lower"),
            ("development", "TAR@1%FAR", 1, summ["candidates"]["fusion_cos|m1"]["TAR@1%FAR"], summ["candidates"]["crnn_plda|m1"]["TAR@1%FAR"], "higher")]
    for m in (1, 4):
        rows += [("locked", "EER", m, lb(folds, f"fusion_cos|m{m}", "main_EER"), lb(folds, f"crnn_plda|m{m}", "main_EER"), "lower"),
                 ("locked", "TAR@1%FAR", m, lb(folds, f"fusion_cos|m{m}", "main_TAR@1%FAR"), lb(folds, f"crnn_plda|m{m}", "main_TAR@1%FAR"), "higher"),
                 ("locked, new tx", "TAR@1%FAR", m, js["subsets"][f"fusion_cos|m{m}"]["new_tx"]["TAR@1%FAR"], js["subsets"][f"crnn_plda|m{m}"]["new_tx"]["TAR@1%FAR"], "higher"),
                 ("locked, ManyTx", "TAR@1%FAR", m, js["subsets"][f"fusion_cos|m{m}"]["manytx"]["TAR@1%FAR"], js["subsets"][f"crnn_plda|m{m}"]["manytx"]["TAR@1%FAR"], "higher"),
                 ("locked", "FAR at dev. threshold", m, lb(folds, f"fusion_cos|m{m}", "FAR_at_development_threshold"), lb(folds, f"crnn_plda|m{m}", "FAR_at_development_threshold"), "lower")]
    for setting, metric, m, a, b, better in rows:
        t = paired(a, b)
        nb = t["n_lower"] if better == "lower" else t["n_higher"]
        js["fusion_cos_vs_primary"][f"{setting}|{metric}|m{m}"] = t
        L.append(f"| {setting} | {metric} | {m} | {t['mean_diff']:+.2f} | {nb}/{t['n']} | {t['p']:.3f} |")
    L += ["", "*The two \"FAR at dev. threshold\" rows are indicative only.* For a fusion system this is not a pure "
          "development threshold. At the locked receivers, `evaluate()` re-standardises each family's scores with the "
          "locked test's own calibration impostors before averaging them, and the development threshold is then "
          "applied to those re-standardised scores. `crnn_plda` gets no such step (one family, raw scores). Part of "
          "`fusion_cos`'s advantage in these two rows is therefore a label-free recalibration that the single-family "
          "system does not receive. The other rows of this table are unaffected (`docs/known_issues.md`)."]
    att = [f["attack"]["systems"][PRIMARY]["strongest_accept"] for f in folds]
    L += ["", f"Strongest spectrum copy accepted on the locked test: `crnn_plda` {ms(att)} (development 20.30). "
          "**`fusion_cos` was not attacked on the locked test** (only the primary system was), so its security on new "
          "hardware is unknown; in development it accepted 26.4 ± 8.0 % of the strongest copies, the highest of the "
          "eligible systems and close to the 30 % bar. The selection is therefore not revised: doing so on the "
          "locked test would be selection on the test set, and the security condition that made a system eligible "
          "is unmeasured for it. It is the first candidate for a new pre-registered study (section F).", ""]

    # ------------------------------------------------------------------ E. corrected spreads
    L += ["## E. Correction: sample standard deviations", "",
          "`results/tables.md` was written by the frozen `scripts/report.py`, which uses `np.nanstd` (population sd, "
          "ddof = 0). With 5 folds the sample sd (ddof = 1) is larger by a factor √(5/4) ≈ 1.118. Means, paired "
          "differences, p values and bootstrap intervals are unaffected. Headline rows with the sample sd:", "",
          "| system | packets | main EER dev | TAR@1%FAR dev | EER locked | TAR@1%FAR locked |", "|---|---|---|---|---|---|"]
    for s in ("crnn_plda", "crnn_cos", "fusion_cos", "fusion_plda"):
        for m in (1, 4):
            key = f"{s}|m{m}"
            d = summ["candidates"][key]
            L.append(f"| {s} | {m} | {ms(d['main_EER'])} | {ms(d['TAR@1%FAR'])} | {ms(lb(folds, key, 'main_EER'))} | "
                     f"{ms(lb(folds, key, 'main_TAR@1%FAR'))} |")
    L += ["",
          "## F. What this changes", "",
          "* **H4 holds as pre-registered** (EER 7.01 % inside 1.66–8.61 %), and the claim it supports is unchanged: "
          "`crnn_plda` keeps working at **new receivers** for devices from the development collection (ManyTx TAR "
          "81.2 % at 1 % FAR vs 87.4 % in development).",
          "* **It does not transfer to never-seen hardware.** For the 11 new transmitters `crnn_plda` accepts 13 % of "
          "genuine packets at 1 % FAR; most genuine packets of a new device are refused, so its owner is asked again and again or locked out. The recommendation and "
          "the conditions of use (`docs/model_card.md`) now exclude this case and send it to a human or to re-training.",
          "* **The pre-registered H4 used EER only.** It should have included TAR at the operating FAR; a future "
          "pre-registration should state an acceptance condition on TAR@1%FAR per device group.",
          "* **Next study (pre-register before running):** `fusion_cos` and `crnn_cos` on never-seen hardware, "
          "including the spectrum-copy attack on the locked receivers, which was measured only for `crnn_plda`; and "
          "a PLDA re-estimated from a few enrolled new devices (does adapting the within-device covariance close the "
          "gap?). This needs fresh never-seen data, because the current locked test has now been looked at.", ""]

    (RES / "lockbox_analysis.json").write_text(json.dumps(js, indent=1), encoding="utf-8")
    (RES / "lockbox_analysis.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
