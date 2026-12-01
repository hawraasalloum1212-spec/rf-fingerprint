"""Step 3: the spectrum-copy attack on every candidate system (the security half of the selection rule).

Needs the networks of run_cv.py (loaded, not retrained). Writes <out_dir>/results/attack/fold<k>.json.
"""
from __future__ import annotations

from _common import dataset, folds_of, setup
from rffa.attacks import run_attack
from rffa.evaluate import QueryCache, evaluate
from rffa.io import save_json
from rffa.pipeline import get_encoders, get_views, load_fold, make_systems, out_dir, quality_masks


def main():
    args, cfg, log = setup(__doc__)
    ds = dataset(cfg)
    for k in folds_of(args, cfg):
        path = out_dir(cfg) / "results" / "attack" / f"fold{k}.json"
        if path.exists():
            log(f"fold {k}: attack results exist, skipped")
            continue
        fold = load_fold(ds, cfg, k, log)
        enc = get_encoders(ds, cfg, fold, ("crnn", "spec"), log=log)
        views = get_views(ds, cfg, fold, enc, log=log)
        systems = make_systems(ds, cfg, fold, views)
        gate = cfg["quality"]["mode"]
        masks = quality_masks(ds, cfg, fold, modes=(gate,))
        qcheck, ok = masks[gate]
        qc = QueryCache(ds, fold.plan)
        thr, gen = {}, {}
        for name, s in systems.items():
            r, raw = evaluate(s, ds, fold.plan, qc, "two", 1, gate, ok, cfg["eval"]["far_targets"], protocols=["week/seen-rx", "week/unseen-rx"])
            thr[name] = r["thresholds"]
            gen[name] = {p: v["score"][(v["label"] == 1) & (v["score"] == v["score"])] for p, v in raw.items()}
        res = run_attack(ds, fold.plan, cfg, systems, thr, qcheck, gen, seed=k, log=log)
        res["fold"] = k
        for name in systems:
            log(f"fold {k}: {name:12s} strongest copy accepted at the 1% FAR threshold: {res['systems'][name]['strongest_accept']:.3f}")
        save_json(res, path)


if __name__ == "__main__":
    main()
