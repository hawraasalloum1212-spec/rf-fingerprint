"""Step 5 (constraint, second part): the networks in 8 bits on a CPU, as an access point would run them (Zahraa nb 45).

Dynamic int8 quantization of the dense and LSTM layers. Reports weight size, CPU latency per packet and the change of the
main EER on the same trials (fold 0 by default). Writes <out_dir>/results/edge/fold<k>.json.
"""
from __future__ import annotations

import copy
import io
import time

import numpy as np
import torch
import torch.nn as nn

from _common import dataset, setup
from rffa.backend import NetView
from rffa.evaluate import QueryCache, evaluate
from rffa.io import save_json
from rffa.pipeline import get_encoders, get_views, load_fold, make_systems, out_dir, quality_masks
from rffa.protocol import MAIN
from rffa.train import Encoder


def size_mb(net):
    b = io.BytesIO()
    torch.save(net.state_dict(), b)
    return b.tell() / 1e6


def latency_ms(enc, c, rx, hw, bs):
    torch.set_num_threads(1)
    enc.embed_complex(c[:bs], rx[:bs], None if hw is None else hw[:bs], bs=bs)
    t0 = time.time()
    reps = 20 if bs == 1 else 3
    for _ in range(reps):
        enc.embed_complex(c[:bs], rx[:bs], None if hw is None else hw[:bs], bs=bs)
    return (time.time() - t0) / reps / bs * 1000


def main():
    args, cfg, log = setup(__doc__)
    ds = dataset(cfg)
    k = (args.folds or [0])[0]
    fold = load_fold(ds, cfg, k, log)
    enc = get_encoders(ds, cfg, fold, ("crnn", "spec"), log=log)
    views = get_views(ds, cfg, fold, enc, log=log)
    gate = cfg["quality"]["mode"]
    ok = quality_masks(ds, cfg, fold, modes=(gate,))[gate][1]
    qc = QueryCache(ds, fold.plan)
    pl = fold.plan
    # the packets the main comparison needs: queries, templates, calibration, PLDA bank
    parts = [qc.get(p, pl.slots[p], 1, gate, ok) for p in MAIN] + [qc.get("cal", pl.cal, 1, gate, ok)]
    parts += [qc.get("look:" + p, pl.look[p], 1, gate, ok) for p in MAIN if p in pl.look]
    sub = np.unique(np.concatenate([q[q >= 0] for q in parts] + [pl.templates["two"][key] for key in pl.templates["two"]] + [fold.bank_idx]))
    cpu = torch.device("cpu")
    res = {"fold": k, "packets_embedded": int(len(sub)), "networks": {}, "systems": {}}
    fp, q8 = {}, {}
    c = ds.iq(sub[:256])
    rx = ds.rx[sub[:256]]
    hw = np.asarray(ds.hw[sub[:256]])
    for kind, encs in enc.items():
        for i, e in enumerate(encs):
            name = f"{kind}_s{i}"
            e32 = Encoder(e.kind, copy.deepcopy(e.net).float(), cpu, e.hw_norm, None if e.spec_norm is None else tuple(t.cpu() for t in e.spec_norm), e.meta)
            qnet = torch.ao.quantization.quantize_dynamic(copy.deepcopy(e32.net), {nn.Linear, nn.LSTM}, dtype=torch.qint8)
            e8 = Encoder(e.kind, qnet, cpu, e.hw_norm, e32.spec_norm, e.meta)
            h = hw if kind == "crnn" else None
            res["networks"][name] = {"MB_fp32": size_mb(e32.net), "MB_int8": size_mb(qnet),
                                     "ms_per_packet_fp32_b1": latency_ms(e32, c, rx, h, 1), "ms_per_packet_int8_b1": latency_ms(e8, c, rx, h, 1),
                                     "ms_per_packet_fp32_b256": latency_ms(e32, c, rx, h, 256), "ms_per_packet_int8_b256": latency_ms(e8, c, rx, h, 256)}
            torch.set_num_threads(max(1, torch.get_num_threads()))
            log(f"edge: {name}: {res['networks'][name]}")
            v = views[kind][i]
            fp[name] = NetView(name, e32, ds, sub, {}, emb=v.get(sub), rxm=v.rxm)
            raw8 = e8.embed_dataset(ds, sub)
            from rffa.train import l2n
            q8[name] = NetView(name, e8, ds, sub, {}, emb=l2n(raw8 - v.rxm[ds.rx[sub]]).astype(np.float32), rxm=v.rxm)
    by_kind = lambda d: {kind: [d[f"{kind}_s{i}"] for i in range(len(enc[kind]))] for kind in enc}
    s32 = make_systems(ds, cfg, fold, by_kind(fp))
    s8 = make_systems(ds, cfg, fold, by_kind(q8))
    for name in s32:
        r32 = evaluate(s32[name], ds, pl, qc, "two", 1, gate, ok, protocols=MAIN)[0]
        r8 = evaluate(s8[name], ds, pl, qc, "two", 1, gate, ok, protocols=MAIN)[0]
        res["systems"][name] = {"main_EER_fp32": r32["main_EER"], "main_EER_int8": r8["main_EER"],
                                "TAR@1%FAR_fp32": r32["main_TAR@1%FAR"], "TAR@1%FAR_int8": r8["main_TAR@1%FAR"]}
        log(f"edge: {name}: EER fp32 {r32['main_EER']:.4f} int8 {r8['main_EER']:.4f}")
    save_json(res, out_dir(cfg) / "results" / "edge" / f"fold{k}.json")


if __name__ == "__main__":
    main()
