"""Step 1: build the ManyTx cache, compute the 94 hardware measurements, and audit the data.

    python scripts/prepare_data.py                    # real data (Colab, reads paths.manytx_zip)
    python scripts/prepare_data.py --synthetic        # small synthetic dataset for the smoke test

Writes <cache_dir>/{X.npy, meta.npz, schema.json, hw.npy} and results/data_audit.json (counts, quality, duplicates).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from _common import ROOT, dataset, setup
from rffa.data import build_cache_from_manytx, load_dataset
from rffa.features import compute_hw_for_dataset
from rffa.io import save_json
from rffa.protocol import device_folds, eligible_devices, receiver_split


def audit(ds, cfg) -> dict:
    """Data checks of Hawraa nb 02 / Zahraa nb 21: NaN, all-zero, clipping, exact duplicates across cells."""
    n_nan = n_zero = 0
    peak = 0.0
    hashes = {}
    dup_cross_cell = 0
    for s in range(0, ds.N, 50000):
        x = np.asarray(ds.X[s:s + 50000])
        n_nan += int((~np.isfinite(x)).any(axis=(1, 2)).sum())
        n_zero += int((np.abs(x).max(axis=(1, 2)) == 0).sum())
        peak = max(peak, float(np.abs(x).max()))
        for i, row in enumerate(x):
            h = hashlib.blake2b(row.tobytes(), digest_size=8).digest()
            cell = (int(ds.tx[s + i]), int(ds.rx[s + i]), int(ds.day[s + i]))
            if h in hashes and hashes[h] != cell:
                dup_cross_cell += 1
            hashes.setdefault(h, cell)
    cnt = np.zeros((len(ds.tx_names), len(ds.rx_names), len(ds.dates)), np.int64)
    np.add.at(cnt, (ds.tx, ds.rx, ds.day), 1)
    train_rx, held_rx = receiver_split(ds, cfg)
    elig = eligible_devices(ds, cfg)
    return {
        "source": ds.source, "packets": ds.N, "transmitters": len(ds.tx_names), "receivers": len(ds.rx_names), "dates": ds.dates,
        "packets_per_day": {ds.dates[d]: int((ds.day == d).sum()) for d in range(len(ds.dates))},
        "nonempty_cells": int((cnt > 0).sum()), "median_packets_per_cell": float(np.median(cnt[cnt > 0])),
        "packets_with_nan": n_nan, "all_zero_packets": n_zero, "max_abs_sample": peak,
        "exact_duplicates_across_cells": dup_cross_cell, "unique_packets": len(hashes),
        "eligible_devices": int(len(elig)), "folds": [len(f) for f in device_folds(ds, cfg)],
        "train_rx": [ds.rx_names[r] for r in train_rx], "held_rx": [ds.rx_names[r] for r in held_rx],
        "hw_nan_rows": int((~np.isfinite(np.asarray(ds.hw))).any(1).sum()) if ds.hw is not None else None,
        "stf_found_share": float((np.asarray(ds.hw[:, -1]) > 0.5).mean()) if ds.hw is not None else None,
    }


def main():
    args, cfg, log = setup(__doc__, lambda ap: ap.add_argument("--synthetic", action="store_true"))
    cdir = Path(cfg["paths"]["cache_dir"])
    if args.synthetic:
        from rffa.synthetic import make_synthetic

        if not (cdir / "hw.npy").exists():
            make_synthetic(cdir)
        log(f"synthetic dataset in {cdir}")
    else:
        build_cache_from_manytx(cfg["paths"]["manytx_zip"], cdir, eq=cfg["data"]["eq"],
                                work_dir=Path(cfg["paths"]["local_dir"] or "/content/rffa_local") / "raw")
        if not (cdir / "hw.npy").exists():
            log("computing the 94 hardware measurements of every packet (a few minutes)")
            ds0 = load_dataset(cdir, cfg["paths"].get("local_dir"), need_hw=False)
            np.save(cdir / "hw.npy", compute_hw_for_dataset(ds0))
    ds = dataset(cfg)
    log(ds.summary())
    rep = audit(ds, cfg)
    for k, v in rep.items():
        log(f"  {k}: {v}")
    save_json(rep, Path(cfg["paths"]["out_dir"]) / "results" / "data_audit.json")
    if not args.synthetic:
        save_json(rep, ROOT / "results" / "data_audit.json")


if __name__ == "__main__":
    main()
