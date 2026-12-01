"""Step 7: which part of the CRNN training recipe explains its result? One change at a time (folds 0 to 2 by default).

Arms (one network, seed 0, each against the base CRNN seed 0 of run_cv.py, same trials):
    no_hw      without the hardware-measurement branch (Hawraa nb 08 variant C vs B)
    no_tgn     without the TGn multipath augmentation (Hawraa nb 10)
    random     random batches instead of receiver-day groups with receiver-matched negatives (Hawraa nb 09, E vs C)
Writes <out_dir>/results/train_ablation/fold<k>.json.
"""
from __future__ import annotations

import copy

from _common import dataset, setup
from rffa.evaluate import QueryCache, evaluate
from rffa.io import save_json
from rffa.pipeline import get_encoders, get_views, load_fold, make_systems, out_dir, quality_masks

ARMS = {"no_hw": {"use_hw": False}, "no_tgn": {"tgn": False}, "random": {"grouped": False}}


def main():
    args, cfg, log = setup(__doc__)
    ds = dataset(cfg)
    one_seed = copy.deepcopy(cfg)
    one_seed["training"]["seeds"] = [0]
    sys_cfg = {"crnn_cos": {"families": [["crnn", "cos"]]}, "crnn_plda": {"families": [["crnn", "plda"]]}}
    for k in (args.folds if args.folds is not None else [0, 1, 2]):
        path = out_dir(cfg) / "results" / "train_ablation" / f"fold{k}.json"
        if path.exists():
            continue
        fold = load_fold(ds, cfg, k, log)
        gate = cfg["quality"]["mode"]
        ok = quality_masks(ds, cfg, fold, modes=(gate,))[gate][1]
        qc = QueryCache(ds, fold.plan)
        res = {"fold": k, "arms": {}}
        for arm, change in [("base", {})] + list(ARMS.items()):
            c2 = copy.deepcopy(one_seed)
            c2["training"]["crnn"].update(change)
            tag = "" if arm == "base" else f"_{arm}"
            enc = get_encoders(ds, one_seed, fold, ("crnn",), tag=tag, log=log, train_cfg=c2)
            views = get_views(ds, one_seed, fold, enc, tag=tag, log=log)
            systems = make_systems(ds, one_seed, fold, views, systems_cfg=sys_cfg)
            res["arms"][arm] = {"best_epoch": enc["crnn"][0].meta.get("best_epoch")}
            for name, s in systems.items():
                for m in cfg["protocol"]["m_list"]:
                    r = evaluate(s, ds, fold.plan, qc, "two", m, gate, ok)[0]
                    res["arms"][arm][f"{name}|m{m}"] = {"main_EER": r["main_EER"], "main_TAR@1%FAR": r["main_TAR@1%FAR"]}
            log(f"fold {k}: arm {arm}: crnn_plda m=1 EER {res['arms'][arm]['crnn_plda|m1']['main_EER']:.4f}")
        save_json(res, path)


if __name__ == "__main__":
    main()
