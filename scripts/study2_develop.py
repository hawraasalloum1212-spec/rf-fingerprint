"""Second study, step 1 (development, before the freeze): choose the PLDA adaptation weight.

Claimed: each fold's 15 unseen ManyTx devices + the 11 transmitters outside ManyTx that were claimed in the first
locked test (their results are already known, so they are development data now). Attackers: the fold's ManyTx attackers.
The 12 test transmitters (the first locked test's non-ManyTx attackers) are never embedded or scored here (asserted).
Nothing is trained: the networks of run_cv.py are reused.

Writes results/study2/dev/fold<k>.json, fold<k>_scores.npz and, once all folds exist, results/study2/dev/choice.json.
Then: copy the chosen weight into configs/study2.yaml (study2.alpha) and PREREGISTRATION_v2.md section 6, and freeze.

    python scripts/study2_develop.py --config configs/study2.yaml [--folds 0 1] [--no-attack]
"""
from __future__ import annotations

import json

from _common import ROOT, dataset, folds_of, setup
from rffa import study2 as S2
from rffa.data import load_dataset
from rffa.io import save_json
from rffa.lockbox import MANIFEST, log_access
from rffa.pipeline import out_dir
from rffa.study2_run import prepare_fold, score_fold


def main():
    args, cfg, log = setup(__doc__, lambda ap: ap.add_argument("--no-attack", action="store_true"))
    assert "study2" in cfg, "run with --config configs/study2.yaml"
    s2 = cfg["study2"]
    if (ROOT / "lockbox" / S2.STUDY / "FROZEN.json").exists():
        raise SystemExit("Study 2 is frozen: the development phase is closed.")
    man = json.load(open(MANIFEST, encoding="utf-8"))
    ds = dataset(cfg)
    dsL = load_dataset(cfg["paths"]["lockbox_dir"] + "/cache")
    log(dsL.summary())
    alphas = {S2.adapt_name(a): float(a) for a in s2["alpha_grid"]}
    dest = ROOT / "results" / S2.STUDY / "dev"
    dest.mkdir(parents=True, exist_ok=True)
    log_access("DEVELOP", f"folds {folds_of(args, cfg)}, weights {list(alphas.values())}, attack {not args.no_attack}", study=S2.STUDY)
    for k in folds_of(args, cfg):
        fold, R, plan, need, tv, lv = prepare_fold(ds, dsL, cfg, k, "dev", man, log)
        res, trial, scores = score_fold(ds, dsL, cfg, k, "dev", R, plan, need, tv, lv, fold.bank_idx, alphas,
                                        attack=not args.no_attack, log=log)
        for d in (dest, out_dir(cfg) / "results" / S2.STUDY / "dev"):
            d.mkdir(parents=True, exist_ok=True)
            save_json(res, d / f"fold{k}.json")
            S2.save_trials(d / f"fold{k}_scores.npz", trial, scores)
    folds = S2.load_folds(dest)
    if len(folds) == cfg["protocol"]["n_folds"]:
        choice = S2.choose_alpha(folds, s2["alpha_grid"], s2["guard_pts"], s2["bar"])
        save_json(choice, dest / "choice.json")
        log_access("DEVELOP-CHOICE", f"chosen weight {choice['chosen_alpha']}", study=S2.STUDY)
        log(f"chosen adaptation weight: {choice['chosen_alpha']}  (results/study2/dev/choice.json)")
        log("next: set study2.alpha in configs/study2.yaml, fill PREREGISTRATION_v2.md section 6, run scripts/study2_freeze.py")
    else:
        log(f"{len(folds)} of {cfg['protocol']['n_folds']} development folds done; the choice is made when all exist")


if __name__ == "__main__":
    main()
