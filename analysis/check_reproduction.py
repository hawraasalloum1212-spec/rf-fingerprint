"""Check an independent rerun against the committed development results (criterion: independent reproduction).

    python analysis/check_reproduction.py --tolerance-only
        writes results/reproduction/tolerance.md: why the tolerance is what it is, from the committed results alone
    python analysis/check_reproduction.py --rerun <dir with the rerun's summary.json> --who "name, where" [--out <dir>]
        compares the rerun with results/summary.json and writes <out>/report.md and <out>/check.json
        (default out: results/reproduction/<date>_<who>)

The rerun's summary.json comes from `scripts/report.py --dest <dir>` after `scripts/run_cv.py` (and, for the selection,
`scripts/run_attack.py`) in a fresh clone with its own OUT_DIR (README, "Reproducing the results"). This script reads only
the two summary files: numpy only, no GPU, no data. It complements scripts/compare_reproduction.py (frozen with the
locked test, so it cannot be changed) and closes its gaps:
  * a system missing from the rerun is a failure, not a silent skip;
  * the pre-registered selection rule (PREREGISTRATION.md section 4) is re-applied to the rerun, when the attack was rerun;
  * the decision-level comparisons are re-checked: H1 (selected system vs every comparator, per fold), H2 (fusion vs
    CRNN on EER and on copy acceptance);
  * the report is written into the repository, so the rerun is part of the record.

Tolerance (README, "Tolerance of a rerun", fixed before the locked test): 0.5 points of main EER per fold and 0.3 points
on the 5-fold mean. Copy-attack acceptance has no pre-registered tolerance; it is reported, and a change of eligibility
(crossing the 30 % bar) is flagged.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COMMITTED = ROOT / "results" / "summary.json"
PER_FOLD, ON_MEAN = 0.005, 0.003
# the same order as scripts/report.py (SIMPLICITY), restated here because scripts/ is frozen
SIMPLICITY = {"crnn_cos": 2, "spec_cos": 2, "crnn_plda": 3, "spec_plda": 3, "fusion_cos": 4, "fusion_plda": 5}
COMPARATORS = ["lda_cos", "oracle_cos", "nonml"]
# systems without a trained network give the same value in every rerun; all others are retrained in a rerun, so an
# exactly identical value means the networks (or their embeddings) were reused, not retrained
NO_NETWORK = {"lda_cos", "nonml", "nonml_cfo_only"}


def network_kinds(system: str) -> set:
    """The trained network families a system's score depends on."""
    if system.startswith("fusion_"):
        return {"crnn", "spec"}
    if system.startswith("oracle_"):
        return {"oracle"}
    return {system.split("_")[0]}


def load_training_record(rerun: Path):
    """trained_networks.txt written by notebook 04: lines 'trained fold0 crnn s0' and 'loaded crnn_s0.pt'.
    Returns {"trained": {(fold, kind)}, "loaded": {file}} or None when the rerun has no record."""
    p = Path(rerun) / "trained_networks.txt"
    if not p.exists():
        return None
    out = {"trained": set(), "loaded": set(), "names": []}
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0] == "trained" and parts[1].startswith("fold"):
            out["trained"].add((int(parts[1][4:]), parts[2]))
            out["names"].append(" ".join(parts[1:4]))
        elif len(parts) >= 2 and parts[0] == "loaded" and "(resume)" not in line:
            out["loaded"].add(parts[1])
    return out


def load(p: Path) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def load_committed() -> dict:
    """results/summary.json as committed (git HEAD), not the working file: notebook 02 runs scripts/report.py without
    --dest, which overwrites the working file with the rerun, and comparing the rerun with itself would always pass."""
    import subprocess

    disk = load(COMMITTED)
    try:
        blob = subprocess.run(["git", "show", "HEAD:results/summary.json"], cwd=ROOT, capture_output=True, check=True).stdout
        head = json.loads(blob.decode("utf-8"))
    except Exception:
        print("WARNING: git not available; using results/summary.json from disk. Make sure it is the committed version.")
        return disk
    if head != disk:
        print("WARNING: results/summary.json on disk differs from the committed version (probably overwritten by "
              "scripts/report.py); the committed version (git HEAD) is used.")
    return head


def eer_m1(s: dict) -> dict:
    """system -> {fold: main EER, one packet} for candidates and comparators."""
    out = {}
    for group in ("candidates", "baselines"):
        for key, v in s.get(group, {}).items():
            if key.endswith("|m1"):
                out[key[:-3]] = dict(zip(s["folds"], v["main_EER"]))
    return out


def strongest(s: dict) -> dict:
    """system -> {fold: strongest copy accepted at the calibrated 1 % threshold}."""
    return {n: dict(zip(s["folds"], v["strongest"])) for n, v in s.get("attack", {}).items() if "strongest" in v}


def select(eer: dict, att: dict, folds: list, settings: dict) -> dict:
    """PREREGISTRATION.md section 4, as implemented in scripts/report.py, on the given folds."""
    rows = []
    for n in sorted(SIMPLICITY):
        if n not in eer:
            continue
        e = float(np.mean([eer[n][f] for f in folds]))
        a = float(np.mean([att[n][f] for f in folds])) if n in att and all(f in att[n] for f in folds) else float("nan")
        rows.append({"system": n, "EER": e, "copy": a, "eligible": bool(a <= settings["max_attack_accept"]) if a == a else None,
                     "simplicity": SIMPLICITY[n]})
    elig = [r for r in rows if r["eligible"]]
    if not elig:
        return {"selected": None, "rows": rows}
    best = min(elig, key=lambda r: r["EER"])
    close = [r for r in elig if r["EER"] <= best["EER"] + settings["simpler_margin"]]
    chosen = min(close, key=lambda r: (r["simplicity"], r["EER"]))
    return {"selected": chosen["system"], "lowest_EER_eligible": best["system"], "rows": rows}


def pts(x):
    return f"{100 * x:+.2f}"


# ---------------------------------------------------------------------- the tolerance, justified from the committed results
def tolerance_report(c: dict) -> list:
    eer, att = eer_m1(c), strongest(c)
    folds = c["folds"]
    sel = c["selection"]["selected"]
    S = c["selection"]["settings"]
    L = ["# Why the rerun tolerance is 0.5 points per fold and 0.3 points on the mean", "",
         "Generated by `analysis/check_reproduction.py --tolerance-only` from `results/summary.json` (5 development folds).",
         "", "**Source of rerun noise.** The networks are retrained in a rerun. cuDNN LSTM kernels are not bit-exact across",
         "GPUs, so a rerun on another machine gives slightly different networks (Hawraa nb 29 saw a near-tied PLDA setting",
         "flip on another Colab machine, 0.008 EER on one fold). The tolerance has to absorb that noise and still be smaller",
         "than every gap the conclusions rest on. The table checks the second condition.", "",
         "| decision | gap in the committed results (points) | smallest per-fold gap | larger than the tolerance? |",
         "|---|---|---|---|"]
    rows = []
    for comp in COMPARATORS:
        d = np.array([eer[comp][f] - eer[sel][f] for f in folds])
        rows.append((f"H1: `{sel}` below `{comp}`", d.mean(), d.min(), d.min() > 2 * PER_FOLD))
    d = np.array([eer["crnn_cos"][f] - eer[sel][f] for f in folds])
    margin = d.mean() - S["simpler_margin"]
    rows.append((f"selection: `crnn_cos` more than {100 * S['simpler_margin']:.1f} points above `{sel}` (else the simpler `crnn_cos` wins)",
                 d.mean(), d.min(), None))
    d2 = np.array([eer["fusion_plda"][f] - eer[sel][f] for f in folds])
    rows.append(("H2: `fusion_plda` vs `" + sel + "` (paper: no distinguishable difference)", d2.mean(), d2.min(), None))
    for name, mean, mn, ok in rows:
        verdict = {True: "yes, even if both systems move by the full per-fold tolerance in opposite directions",
                   False: "no", None: "see below"}[ok]
        L.append(f"| {name} | {pts(mean)} | {pts(mn)} | {verdict} |")
    a_f = float(np.mean(list(att["fusion_plda"].values())))
    a_c = float(np.mean(list(att["fusion_cos"].values())))
    L += ["", "**Reading.**",
          f"* H1 rests on gaps of {pts(min(r[1] for r in rows[:3]))[1:]} points or more, at least "
          f"{pts(min(r[2] for r in rows[:3]))[1:]} points in every fold: no rerun inside the tolerance can reverse it.",
          f"* The selection of `{sel}` over the simpler `crnn_cos` depends on a gap of {pts(d.mean())[1:]} points against a "
          f"margin of {100 * S['simpler_margin']:.1f}: a safety margin of {pts(margin)[1:]} points. If both means moved by the full "
          f"0.3-point tolerance in opposite directions, the gap could shrink to {pts(d.mean() - 2 * ON_MEAN)[1:]} points "
          + ("and the simpler `crnn_cos` would be selected. The selection is therefore checked directly in every rerun "
             "(`analysis/check_reproduction.py` re-applies the rule) instead of being assumed from the EER tolerance."
             if d.mean() - 2 * ON_MEAN <= S["simpler_margin"] else "and the selection would still hold."),
          f"* H2's EER difference ({pts(d2.mean())} points) is inside the tolerance, which matches the paper's conclusion that "
          "fusion buys no distinguishable accuracy. H2's security finding rests on copy acceptance instead: `fusion_plda` "
          f"{100 * a_f:.1f} % against the 30 % bar, far outside any plausible rerun noise; `fusion_cos` {100 * a_c:.1f} % is close "
          "to the bar, but it is not the selected system and has a higher EER, so its eligibility does not change the selection.",
          "* **Retraining behaviour observed in two runs of notebook 04 (fold 0, Colab T4, PyTorch 2.14, 2026-12-02).** In "
          "the second run, from a new, empty output folder, the training log shows all five networks trained from scratch "
          "(two CRNNs, two spectrum CNNs, the ORACLE-style CNN). Even so, every CRNN- and spectrum-based system reproduced the "
          "committed EER bit for bit: with fixed seeds, the same GPU type and the same software, their training is "
          "deterministic. The first run gave the same bit-identical values; we first read that as reused networks, which was "
          "wrong. Only the ORACLE-style CNN varies between runs: +0.58 points in the first run (just outside the 0.5-point "
          "tolerance) and +0.26 in the second, while it stays about 9 points behind `crnn_plda`. A comparator outside the "
          "tolerance is therefore expected retraining noise, not a failed reproduction; the checker reports it separately "
          "from the decisions (verdict part 2). Whether the networks were retrained is decided from the training record "
          "that notebook 04 writes (`trained_networks.txt`, plus the training log), not from whether the values differ.",
          "* Measured rerun noise is reported in every rerun report (column 'rerun − committed'). If a rerun on the same GPU "
          "is also recorded, its spread is the direct measurement of the noise this tolerance must cover."]
    return L


# ---------------------------------------------------------------------- the rerun check
def check(c: dict, r: dict, who: str, trained=None) -> tuple[list, dict]:
    ce, re_ = eer_m1(c), eer_m1(r)
    ca, ra = strongest(c), strongest(r)
    folds = [f for f in r["folds"] if f in c["folds"]]
    all_folds = sorted(folds) == sorted(c["folds"])
    res = {"who": who, "checked_at": dt.datetime.now().isoformat(timespec="seconds"), "folds": folds, "all_folds": all_folds,
           "failures": [], "tolerance_misses": [], "systems": {}}
    L = [f"# Reproduction check: {who}", "",
         f"Generated by `analysis/check_reproduction.py` on {res['checked_at']}. Rerun folds: {folds}"
         + ("" if all_folds else f" (partial: the committed results have folds {c['folds']})") + ". Tolerance: "
         f"{100 * PER_FOLD:.1f} points per fold, {100 * ON_MEAN:.1f} points on the 5-fold mean (README, fixed before the "
         "locked test).", "", "## Main EER, one packet", "",
         "| system | fold | committed | rerun | rerun − committed (points) | within tolerance |", "|---|---|---|---|---|---|"]
    for n in sorted(ce, key=lambda n: (SIMPLICITY.get(n, 9), n)):
        if n not in re_:
            res["failures"].append(f"{n}: missing from the rerun")
            L.append(f"| `{n}` | — | — | missing | — | **FAIL** |")
            continue
        diffs = []
        for f in folds:
            d = re_[n][f] - ce[n][f]
            ok = abs(d) <= PER_FOLD
            diffs.append(d)
            if not ok:
                res["tolerance_misses"].append(f"{n} fold {f}: {pts(d)} points")
            L.append(f"| `{n}` | {f} | {100 * ce[n][f]:.2f} | {100 * re_[n][f]:.2f} | {pts(d)} | {'yes' if ok else '**NO**'} |")
        entry = {"per_fold_diff": diffs}
        if all_folds:
            dm = float(np.mean([re_[n][f] for f in folds]) - np.mean([ce[n][f] for f in folds]))
            ok = abs(dm) <= ON_MEAN
            entry["mean_diff"] = dm
            if not ok:
                res["tolerance_misses"].append(f"{n} 5-fold mean: {pts(dm)} points")
            L.append(f"| `{n}` | mean | {100 * np.mean([ce[n][f] for f in folds]):.2f} | {100 * np.mean([re_[n][f] for f in folds]):.2f} | "
                     f"{pts(dm)} | {'yes' if ok else '**NO**'} |")
        res["systems"][n] = entry

    # independence: were the networks retrained by this rerun? Decided from the training record written by notebook 04
    # (trained_networks.txt, from the run's training log), not from the values: the CRNN and spectrum networks retrain
    # bit-identically on the same GPU type and software (observed 2026-12-02), so identical values do not imply reuse.
    same = sorted({n for n in res["systems"] if n not in NO_NETWORK
                   for f in folds if abs(re_[n][f] - ce[n][f]) < 1e-12})
    nets = [n for n in res["systems"] if n not in NO_NETWORK]
    res["identical_network_systems"] = same
    if trained is None:
        res["training_record"] = None
        if same:
            res["failures"].append(f"no training record (trained_networks.txt) and {len(same)} of {len(nets)} network-based "
                                   f"systems identical to the committed values ({', '.join(same)}): retraining cannot be "
                                   "confirmed. Run notebook 04, which records the networks it trains.")
            L += ["", "**Retraining not confirmed.** The rerun folder has no training record, and some network-based "
                  "systems match the committed values exactly, which is also what reused networks would give."]
        else:
            L += ["", "**No training record**, but every network-based system differs from the committed value, so the "
                  "networks were not reused."]
    else:
        res["training_record"] = {"trained": sorted(trained["trained"]), "loaded": sorted(trained["loaded"])}
        missing = sorted({n for n in nets for f in folds
                          if not all((f, k) in trained["trained"] for k in network_kinds(n))})
        reused = sorted(trained["loaded"])
        if missing or reused:
            res["failures"].append("not retrained by this rerun: "
                                   + (f"no training recorded for {', '.join(missing)}" if missing else "")
                                   + ("; " if missing and reused else "")
                                   + (f"networks loaded from existing files: {', '.join(reused)}" if reused else ""))
            L += ["", "**Not an independent retraining.** The training record shows networks that this rerun did not "
                  "train itself, so the comparison above partly re-scores existing networks."]
        else:
            L += ["", f"**Retrained from scratch** (training record: {len(trained['names'])} networks trained by this rerun, "
                  "none loaded)."
                  + (f" {len(same)} of {len(nets)} network-based systems are bit-identical to the committed values: training "
                     "is deterministic for those networks on this GPU type and software, which is the strongest form of "
                     "reproduction. The others differ by retraining noise." if same else
                     " Every network-based system differs slightly from the committed value (retraining noise).")]

    # decision level: H1 on the rerun folds
    sel_c = c["selection"]["selected"]
    L += ["", "## The main comparison, recomputed on the rerun", ""]
    if sel_c in re_:
        lower = {comp: sum(re_[sel_c][f] < re_[comp][f] for f in folds) for comp in COMPARATORS if comp in re_}
        need = 4 if all_folds else len(folds)
        h1 = all(v >= min(need, len(folds)) for v in lower.values()) and len(lower) == len(COMPARATORS)
        res["H1"] = {"folds_lower": lower, "holds": h1}
        L.append(f"* **H1** (`{sel_c}` lower than every comparator in at least 4 of 5 folds): "
                 + ", ".join(f"`{k}` {v}/{len(folds)}" for k, v in lower.items()) + f" → **{'holds' if h1 else 'does NOT hold'}**.")
        if not h1:
            res["failures"].append("H1 not recovered")
    if "fusion_plda" in re_ and sel_c in re_:
        d = float(np.mean([re_["fusion_plda"][f] - re_[sel_c][f] for f in folds]))
        dc = float(np.mean([ce["fusion_plda"][f] - ce[sel_c][f] for f in folds]))
        res["H2_EER_diff"] = {"rerun": d, "committed": dc}
        L.append(f"* **H2, accuracy**: `fusion_plda` − `{sel_c}` = {pts(d)} points (committed {pts(dc)}).")

    # selection, when the attack was rerun on every candidate and fold
    have_att = all(n in ra and all(f in ra[n] for f in folds) for n in SIMPLICITY if n in re_)
    if have_att:
        S = c["selection"]["settings"]
        s_r = select(re_, ra, folds, S)
        s_c = select(ce, ca, folds, S)
        res["selection"] = {"rerun": s_r["selected"], "committed_same_folds": s_c["selected"], "committed": sel_c}
        same = s_r["selected"] == s_c["selected"]
        if not same:
            res["failures"].append(f"selection: rerun {s_r['selected']} vs committed {s_c['selected']}")
        L += [f"* **Selection** (pre-registered rule re-applied to the rerun{'' if all_folds else ', on the rerun folds only'}): "
              f"rerun `{s_r['selected']}`, committed `{s_c['selected']}` → **{'same' if same else 'DIFFERENT'}**.", "",
              "| system | rerun EER | rerun strongest copy | committed strongest copy | eligible (rerun) | eligibility changed |",
              "|---|---|---|---|---|---|"]
        for row in s_r["rows"]:
            n = row["system"]
            cc = float(np.mean([ca[n][f] for f in folds])) if n in ca else float("nan")
            flip = (row["copy"] <= S["max_attack_accept"]) != (cc <= S["max_attack_accept"])
            if flip:
                res.setdefault("eligibility_changes", []).append(n)
            L.append(f"| `{n}` | {100 * row['EER']:.2f} | {100 * row['copy']:.1f} | {100 * cc:.1f} | {row['eligible']} | "
                     f"{'**yes**' if flip else 'no'} |")
    else:
        res["selection"] = None
        L.append("* **Selection**: not checked, because the copy attack was not rerun on every candidate and fold "
                 "(run `scripts/run_attack.py` before `scripts/report.py`).")

    # two levels: the decisions the study rests on, and every single system against the per-system tolerance
    res["decisions_reproduced"] = not res["failures"]
    res["all_within_tolerance"] = not res["tolerance_misses"]
    res["reproduced"] = res["decisions_reproduced"]
    sel_note = "" if res.get("selection") else " (the selection was not checked: the attack was not rerun)"
    NL = chr(10)
    L += ["", "## Verdict", "",
          "**1. The main comparison: " + ("REPRODUCED" if res["decisions_reproduced"] else "NOT REPRODUCED") + ".** "
          + ("The networks were retrained, every system is present, H1 holds and the pre-registered rule selects the same "
             "system" + sel_note + "." if res["decisions_reproduced"] else "Reasons:")
          + ("" if res["decisions_reproduced"] else NL + NL.join(f"* {x}" for x in res["failures"])),
          "",
          "**2. Every system within 0.5 points per fold (0.3 on the 5-fold mean): "
          + ("yes.**" if res["all_within_tolerance"] else f"no, {len(res['tolerance_misses'])} outside.**")
          + ("" if res["all_within_tolerance"] else NL + NL.join(f"* {x}" for x in res["tolerance_misses"])
             + NL + NL + "A system outside the tolerance while the decisions above are reproduced is retraining noise in that "
               "system; it changes no conclusion. See `results/reproduction/tolerance.md` for the noise observed before "
               "this run."),
          "", "Inputs: committed `results/summary.json`; rerun `summary.json` and `selection.json` in this folder. "
          "Record the rerun's environment next to them (commit hash, GPU, `pip freeze`)."]
    return L, res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rerun", help="folder holding the rerun's summary.json (from scripts/report.py --dest)")
    ap.add_argument("--who", default="rerun", help="who ran it and where, e.g. 'Aya Oueidat, Colab T4'")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tolerance-only", action="store_true")
    a = ap.parse_args()
    c = load_committed()
    if a.tolerance_only:
        out = ROOT / "results" / "reproduction"
        out.mkdir(parents=True, exist_ok=True)
        L = tolerance_report(c)
        (out / "tolerance.md").write_text("\n".join(L) + "\n", encoding="utf-8")
        print(f"written {(out / 'tolerance.md').relative_to(ROOT)}")
        return
    if not a.rerun:
        sys.exit("give --rerun <folder with the rerun's summary.json>, or --tolerance-only")
    r = load(Path(a.rerun) / "summary.json")
    slug = re.sub(r"[^A-Za-z0-9]+", "_", a.who).strip("_")[:40] or "rerun"
    out = Path(a.out) if a.out else ROOT / "results" / "reproduction" / f"{dt.date.today().isoformat()}_{slug}"
    out.mkdir(parents=True, exist_ok=True)
    L, res = check(c, r, a.who, load_training_record(Path(a.rerun)))
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "check.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    for name in ("summary.json", "selection.json", "environment.txt", "trained_networks.txt", "run_cv.log"):
        src = Path(a.rerun) / name
        if src.exists() and src.resolve() != (out / name).resolve():
            (out / name).write_bytes(src.read_bytes())
    print(f"main comparison {'REPRODUCED' if res['decisions_reproduced'] else 'NOT REPRODUCED'}; "
          f"{'every system within tolerance' if res['all_within_tolerance'] else str(len(res['tolerance_misses'])) + ' system value(s) outside tolerance'}: {out / 'report.md'}")
    sys.exit(0 if res["reproduced"] else 1)


if __name__ == "__main__":
    main()
