"""Step 6: which frequencies does each system rely on? Band occlusion (Zahraa nb 42), fold 0 by default.

Each 1.5625 MHz band is removed from the templates and the tested packets of the main protocols; the rise of the main
EER is the band's importance. A system that leans on the band edges reads the receiver, not the transmitter.
Writes <out_dir>/results/explain/fold<k>.json.
"""
from __future__ import annotations

import numpy as np

from _common import dataset, setup
from rffa.backend import transformed_view
from rffa.evaluate import QueryCache, evaluate
from rffa.io import save_json
from rffa.pipeline import get_encoders, get_views, load_fold, make_systems, out_dir
from rffa.protocol import MAIN
from rffa.signal import freq_axis_mhz


def main():
    args, cfg, log = setup(__doc__)
    ds = dataset(cfg)
    k = (args.folds or [0])[0]
    fold = load_fold(ds, cfg, k, log)
    enc = get_encoders(ds, cfg, fold, ("crnn", "spec"), log=log)
    views = get_views(ds, cfg, fold, enc, log=log)
    systems = make_systems(ds, cfg, fold, views)
    pl = fold.plan
    qc = QueryCache(ds, pl)
    Qs = [qc.get(p, pl.slots[p], 1, "none", None) for p in MAIN]
    qidx = np.unique(np.concatenate([q[q >= 0] for q in Qs]))
    tidx = np.unique(np.concatenate(list(pl.templates["two"].values())))
    change = np.union1d(qidx, tidx)
    f = freq_axis_mhz(ds.X.shape[1])
    edges = np.linspace(-12.5, 12.5, 17)
    base = {n: evaluate(s, ds, pl, qc, "two", 1, "none", None, protocols=MAIN)[0]["main_EER"] for n, s in systems.items()}
    res = {"fold": k, "bands_mhz": edges.tolist(), "base_EER": base, "EER_rise": {n: [] for n in systems}}
    allv = {v.name: v for vs in views.values() for v in vs}
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (f >= lo) & (f < hi)

        def occlude(c, rx, mask=mask):
            X = np.fft.fftshift(np.fft.fft(c, axis=1), axes=1)
            X[:, mask] = 0
            return np.fft.ifft(np.fft.ifftshift(X, axes=1), axis=1)

        newv = {n: transformed_view(v, ds, change, occlude, v.idx) for n, v in allv.items()}
        for n, s in systems.items():
            e = evaluate(s.rebind(newv), ds, pl, qc, "two", 1, "none", None, protocols=MAIN)[0]["main_EER"]
            res["EER_rise"][n].append(e - base[n])
        log(f"explain: band {lo:+.2f} to {hi:+.2f} MHz: " + ", ".join(f"{n} {res['EER_rise'][n][-1]:+.4f}" for n in systems))
    save_json(res, out_dir(cfg) / "results" / "explain" / f"fold{k}.json")


if __name__ == "__main__":
    main()
