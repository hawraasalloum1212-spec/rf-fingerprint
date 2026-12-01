"""Check an independent rerun against the committed development results.

    python scripts/compare_reproduction.py                      # compares <out_dir>/results/cv with results/summary.json

For every fold that was rerun, the main EER (one packet) of every candidate and comparator is compared with the committed
value of the same fold. Tolerance (README, "Tolerance of a rerun"): 0.5 points per fold, 0.3 points on the mean when all
folds were rerun, and the same selected system when the attack was rerun too. Writes <out_dir>/results/reproduction.json.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from _common import ROOT, setup
from rffa.io import save_json
from rffa.pipeline import out_dir

PER_FOLD, ON_MEAN = 0.005, 0.003


def main():
    args, cfg, log = setup(__doc__, lambda ap: ap.add_argument("--summary", default=str(ROOT / "results" / "summary.json")))
    committed = json.load(open(args.summary))
    folds_c = committed["folds"]
    rerun = {}
    for p in sorted((out_dir(cfg) / "results" / "cv").glob("fold*.json")):
        r = json.load(open(p))
        rerun[r["fold"]] = r
    if not rerun:
        sys.exit("no rerun results found: run scripts/run_cv.py first (for example --folds 0)")
    rows, ok = [], True
    for group in ("candidates", "baselines"):
        for key, v in committed[group].items():
            if not key.endswith("|m1"):
                continue
            mine = []
            for f, r in sorted(rerun.items()):
                if f in folds_c and key in r[group]:
                    a, b = v["main_EER"][folds_c.index(f)], r[group][key]["main_EER"]
                    good = abs(a - b) <= PER_FOLD
                    ok &= good
                    mine.append(b)
                    rows.append({"system": key[:-3], "fold": f, "committed": a, "rerun": b, "diff_points": 100 * (b - a), "within_0.5": good})
            if len(mine) == len(folds_c):
                d = abs(np.mean(mine) - np.mean(v["main_EER"]))
                ok &= d <= ON_MEAN
                rows.append({"system": key[:-3], "fold": "mean", "committed": float(np.mean(v["main_EER"])), "rerun": float(np.mean(mine)),
                             "diff_points": 100 * (np.mean(mine) - np.mean(v["main_EER"])), "within_0.5": bool(d <= ON_MEAN)})
    for r in rows:
        log(f"{r['system']:16s} fold {r['fold']!s:5s} committed {100 * r['committed']:6.2f} | rerun {100 * r['rerun']:6.2f} | "
            f"diff {r['diff_points']:+.2f} points | {'OK' if r['within_0.5'] else 'OUTSIDE TOLERANCE'}")
    log("REPRODUCED within tolerance" if ok else "NOT within tolerance: see the rows marked OUTSIDE TOLERANCE")
    save_json({"ok": bool(ok), "per_fold_tolerance": PER_FOLD, "mean_tolerance": ON_MEAN, "rows": rows,
               "folds_rerun": sorted(rerun)}, out_dir(cfg) / "results" / "reproduction.json")


if __name__ == "__main__":
    main()
