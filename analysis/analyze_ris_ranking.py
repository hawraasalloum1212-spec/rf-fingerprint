"""Does the selection still hold under the RIS constraint? (descriptive, written after the locked test)

Reads only results/summary.json (key `ris`, the 5 development folds of scripts/run_ris.py). For every RIS condition it
ranks the three systems that were eligible under the security bar (crnn_plda, crnn_cos, fusion_cos) and the excluded
fusion_plda, and counts in how many folds each beats the selected crnn_plda. No packet is read and nothing is re-scored.

Two EERs per system, both pooled over the two week-later protocols as in the RIS table of results/tables.md:
  all packets      every tested packet is scored (no quality check)
  packets that pass  only packets the per-receiver quality check accepts (the others would be sent again)
At 0 dB no packet passes, so only 'all packets' exists there.

Writes results/ris_ranking.md and results/ris_ranking.json.

Usage: python analysis/analyze_ris_ranking.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
PRIMARY = "crnn_plda"
ELIGIBLE = ["crnn_plda", "crnn_cos", "fusion_cos"]
SHOWN = ELIGIBLE + ["fusion_plda"]
ORDER = ["none|clean", "strongest|20dB", "none|20dB", "random|20dB", "strongest|10dB", "none|10dB", "random|10dB",
         "strongest|0dB", "none|0dB"]


def main():
    summ = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
    folds = summ["ris"]
    assert len(folds) == 5, len(folds)
    out = {}
    L = ["# Selection under the RIS constraint (descriptive)", "",
         "Written after the locked test by `analysis/analyze_ris_ranking.py` from `results/summary.json` (`ris`, 5 "
         "development folds). Main EER in percent, one packet, mean over folds; in brackets, the number of folds in "
         "which the system is lower than the selected `crnn_plda`. 'pass' = EER on the packets that pass the quality "
         "check. Templates and thresholds are those set without the RIS. Lowest eligible value per row in bold. "
         "`fusion_plda` is shown for reference; it is excluded by the security bar.", "",
         "| condition | " + " | ".join(f"{s} all | {s} pass" for s in SHOWN) + " | best eligible (all packets) |",
         "|---|" + "---|" * (2 * len(SHOWN) + 1)]
    for c in ORDER:
        if c not in folds[0]["conditions"]:
            continue
        base = np.array([f["conditions"][c][PRIMARY]["main_EER"] for f in folds])
        row, rec = [], {}
        for s in SHOWN:
            a = np.array([f["conditions"][c][s]["main_EER"] for f in folds])
            w = np.array([f["conditions"][c][s]["with_check"]["EER"] for f in folds], float)
            rec[s] = {"all": float(100 * a.mean()), "pass": None if np.all(np.isnan(w)) else float(100 * np.nanmean(w)),
                      "folds_lower_than_primary": int((a < base).sum()), "per_fold_all": (100 * a).round(3).tolist()}
        best = min(ELIGIBLE, key=lambda s: rec[s]["all"])
        bestp = None if rec[PRIMARY]["pass"] is None else min(ELIGIBLE, key=lambda s: rec[s]["pass"])
        for s in SHOWN:
            r = rec[s]
            a = f"{r['all']:.2f}" + ("" if s == PRIMARY else f" ({r['folds_lower_than_primary']}/5)")
            p = "—" if r["pass"] is None else f"{r['pass']:.2f}"
            if s == best:
                a = f"**{a}**"
            if s == bestp:
                p = f"**{p}**"
            row += [a, p]
        rec["best_eligible_all"] = best
        rec["best_eligible_pass"] = bestp
        out[c] = rec
        L.append(f"| {c.replace('|', ', ')} | " + " | ".join(row) + f" | {best} |")

    def gap(c, s):
        return out[c][s]["all"] - out[c][PRIMARY]["all"]

    L += ["", "## Reading", "",
          f"* **Clean and 20 dB: the selection holds.** `crnn_plda` is the best eligible system in every condition; "
          f"`fusion_cos` is lower in at most {max(out[c]['fusion_cos']['folds_lower_than_primary'] for c in ORDER[:4])} "
          "of 5 folds.",
          f"* **10 dB without the adaptive RIS: the selection reverses.** `fusion_cos` is lower than `crnn_plda` "
          f"(no RIS {gap('none|10dB', 'fusion_cos'):+.2f} points, {out['none|10dB']['fusion_cos']['folds_lower_than_primary']}/5 folds; "
          f"random RIS {gap('random|10dB', 'fusion_cos'):+.2f}, {out['random|10dB']['fusion_cos']['folds_lower_than_primary']}/5), "
          f"also on the packets that pass ({out['none|10dB']['fusion_cos']['pass']:.2f} vs {out['none|10dB'][PRIMARY]['pass']:.2f} %). "
          "Only about 30 % of packets pass the check there, so this is a regime where the system is barely usable anyway.",
          f"* **10 dB with the adaptive RIS: level.** `crnn_plda` {out['strongest|10dB'][PRIMARY]['all']:.2f} vs `fusion_cos` "
          f"{out['strongest|10dB']['fusion_cos']['all']:.2f} % ({out['strongest|10dB']['fusion_cos']['folds_lower_than_primary']}/5 folds); "
          "the adaptive RIS restores the selected system's position.",
          f"* **0 dB: `crnn_cos` is lowest** ({out['none|0dB']['crnn_cos']['all']:.2f} vs {out['none|0dB'][PRIMARY]['all']:.2f} %), "
          "but every system is above 25 % and no packet passes the check, so the ranking has no practical meaning.",
          f"* **The PLDA advantage shrinks as the link degrades.** `crnn_cos` − `crnn_plda`: "
          f"{gap('none|clean', 'crnn_cos'):+.2f} points clean, {gap('none|20dB', 'crnn_cos'):+.2f} at 20 dB, "
          f"{gap('none|10dB', 'crnn_cos'):+.2f} at 10 dB, {gap('none|0dB', 'crnn_cos'):+.2f} at 0 dB. The excluded "
          f"`fusion_plda` goes from the lowest EER at 20 dB (except with a random RIS) to the highest of the four at 10 dB without the adaptive RIS. As on the never-seen transmitters of "
          "the locked test (`results/lockbox_analysis.md`, section C), the PLDA back-end, learned on clean training "
          "conditions, helps less when the test conditions move away from them.",
          "* **Not measured:** the copy attack under the RIS. Whether `fusion_cos` would still pass the security bar at "
          "10 dB is unknown.", "",
          "**Conclusion for readers.** The pre-registered choice (`crnn_plda`) holds wherever the system is usable: SNR "
          "of 20 dB or more, or 10 dB with the adaptive RIS. Below that, the ranking is unstable and the quality check "
          "refuses most or all packets, so the choice of system matters less than handing the device to another factor."]
    (RES / "ris_ranking.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (RES / "ris_ranking.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
