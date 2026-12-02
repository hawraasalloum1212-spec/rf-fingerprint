"""Second study, step 3: score the four candidates ONCE on the 12 test transmitters. Nothing is trained or tuned.

Claimed: each fold's 15 unseen ManyTx devices + the 12 transmitters outside ManyTx that were only attackers in the first
locked test (never enrolled; no genuine trial of theirs was ever scored). Attackers: the fold's 15 ManyTx attackers +
the 11 development transmitters. Candidates: crnn_cos, crnn_plda, fusion_cos and, unless development dropped it,
crnn_plda_adapt with the frozen weight. The copy attack is run on every candidate.

Refused before the freeze (lockbox/study2/FROZEN.json) or after any change to the frozen files. A second run needs
--rerun-reason, which is logged. Writes results/study2/test/fold<k>.json and fold<k>_scores.npz.

    python scripts/study2_test.py --config configs/study2.yaml
"""
from __future__ import annotations

import json

from _common import ROOT, dataset, folds_of, setup
from rffa import study2 as S2
from rffa.data import load_dataset
from rffa.io import save_json
from rffa.lockbox import MANIFEST, log_access, verify_freeze
from rffa.pipeline import out_dir
from rffa.study2_run import prepare_fold, score_fold


def main():
    args, cfg, log = setup(__doc__, lambda ap: ap.add_argument("--rerun-reason", default=None))
    assert "study2" in cfg, "run with --config configs/study2.yaml"
    rec = verify_freeze(study=S2.STUDY)
    dest = ROOT / "results" / S2.STUDY / "test"
    if dest.exists() and any(dest.glob("fold*.json")) and not args.rerun_reason:
        raise SystemExit("The study 2 test was already scored. A rerun needs --rerun-reason, which is logged and must be reported.")
    alpha = cfg["study2"]["alpha"]
    assert alpha is not None, "configs/study2.yaml has no adaptation weight (the freeze should have refused)"
    alphas = {} if str(alpha) == "none" else {"crnn_plda_adapt": float(alpha)}
    log_access("EVALUATE", f"frozen {rec['frozen_at']} git {rec.get('git_commit')} weight {alpha}"
               + (f" | RERUN: {args.rerun_reason}" if args.rerun_reason else ""), study=S2.STUDY)
    man = json.load(open(MANIFEST, encoding="utf-8"))
    ds = dataset(cfg)
    dsL = load_dataset(cfg["paths"]["lockbox_dir"] + "/cache")
    log(dsL.summary())
    dest.mkdir(parents=True, exist_ok=True)
    for k in folds_of(args, cfg):
        fold, R, plan, need, tv, lv = prepare_fold(ds, dsL, cfg, k, "test", man, log)
        res, trial, scores = score_fold(ds, dsL, cfg, k, "test", R, plan, need, tv, lv, fold.bank_idx, alphas, attack=True, log=log)
        res["frozen"] = rec["frozen_at"]
        for d in (dest, out_dir(cfg) / "results" / S2.STUDY / "test"):
            d.mkdir(parents=True, exist_ok=True)
            save_json(res, d / f"fold{k}.json")
            S2.save_trials(d / f"fold{k}_scores.npz", trial, scores)
        g = {n: res["systems"][n]["groups"]["new_hardware"]["TAR@1%FAR"] for n in res["systems"]}
        log_access("RESULT", f"fold {k}: TAR@1%FAR new hardware " + ", ".join(f"{n} {v:.3f}" for n, v in g.items()), study=S2.STUDY)
    log("done: python scripts/study2_report.py --config configs/study2.yaml")


if __name__ == "__main__":
    main()
