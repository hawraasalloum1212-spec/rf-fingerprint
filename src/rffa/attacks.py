"""The spectrum-copy attack (Zahraa nb 41 to 53, run on Hawraa's system in her nb 30).

The attacker listens at the receiver on the enrollment day and records up to `listen_max` packets of the claimed device
and of itself: their average log spectrum and median CFO. A week later it sends its own packets
    no attack        unchanged (an ordinary unseen impostor)
    shift            moved in frequency to the claimed device's CFO
    shift+exact      then a gain per frequency bin that turns its average spectrum into the claimed device's
    shift+band       the same gain kept inside the WiFi band (at most 30 dB) and never below the noise floor:
                     "the attacker that builds its preamble", the strongest realistic level in Zahraa nb 53
Forged packets keep the attacker's own transmit power; the hardware measurements are recomputed from the forged samples.
The attacker may resend until a packet passes the quality check, so acceptance is reported among passing packets.
"""
from __future__ import annotations

import numpy as np
import torch

from . import signal as sg
from .features import hw_raw
from .metrics import eer

LEVELS = ["no attack", "shift", "shift+exact", "shift+band"]


def _listen(ds, t, r, day, n, dev):
    ii = ds.cell(t, r, day)[:n]
    if len(ii) < 10:
        return None
    z = torch.from_numpy(ds.iq(ii)).to(dev)
    return sg.spectrum_db(z).mean(0), float(sg.cfo_khz(z).median())


def forge_jobs(ds, plan, cfg, protocol_rx: dict, seed: int = 0):
    """(claimed V, receiver r, attacker A, attacker packets) for every week-later protocol."""
    a = cfg["attack"]
    rng = np.random.default_rng(seed)
    D = plan.days
    jobs = []
    for pname, rxs in protocol_rx.items():
        for V in plan.claimed:
            for r in rxs:
                if plan.template_idx("two", V, r) is None:
                    continue
                att = [A for A in plan.attackers if len(ds.cell(A, r, D["test_day"])) >= 1 and ds.n_cell(A, r, D["enroll_day"]) >= 10]
                for A in rng.permutation(att)[: a.get("attackers_per_link", 5)]:
                    pk = ds.cell(A, r, D["test_day"])[: a["per_pair"]]
                    jobs.append((pname, int(V), int(r), int(A), pk))
    return jobs


def run_attack(ds, plan, cfg, systems: dict, thresholds: dict, qcheck, genuine: dict, variant="two", seed=0, log=print, prx=None,
               groups: dict | None = None):
    """systems: name -> System (whose fusion stats are already set by evaluate()). thresholds: name -> {far: thr}.
    genuine: name -> {protocol: genuine scores} (for the genuine-vs-forged EER). groups: optional name -> claimed device
    ids; the strongest-copy acceptance is then also reported per group of claimed devices. Returns a results dict."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a = cfg["attack"]
    L = ds.X.shape[1]
    D = plan.days
    inband = sg.band_mask(L, -a["band_mhz"], a["band_mhz"] + 1e-9, dev).float()
    f = sg.freq_axis_mhz(L)
    noise_bins = torch.from_numpy((np.abs(f) >= a["noise_mhz"][0]) & (np.abs(f) <= a["noise_mhz"][1])).to(dev)
    prx = prx or {"week/seen-rx": plan.rx_sets["train_rx"], "week/unseen-rx": plan.rx_sets["held_rx"]}
    jobs = forge_jobs(ds, plan, cfg, prx, seed)
    log(f"attack: {len(jobs)} (claimed device, receiver, attacker) links")
    views = {v.name: v for s in systems.values() for fam in s.families for v in fam.views}
    acc = {s: {p: {lv: [] for lv in LEVELS} for p in prx} for s in systems}
    passed = {p: {lv: [] for lv in LEVELS} for p in prx}
    cache = {}
    for (pname, V, r, A, pk) in jobs:
        key_v, key_a = (V, r), (A, r)
        if key_v not in cache:
            cache[key_v] = _listen(ds, V, r, D["enroll_day"], a["listen_max"], dev)
        if key_a not in cache:
            cache[key_a] = _listen(ds, A, r, D["enroll_day"], a["listen_max"], dev)
        tv, ta = cache[key_v], cache[key_a]
        if tv is None or ta is None:
            continue
        x = np.asarray(ds.X[pk], np.float64)
        pw = (np.abs(x[..., 0] + 1j * x[..., 1]) ** 2).mean(1)
        z0 = torch.from_numpy(ds.iq(pk)).to(dev)
        dk = tv[1] - ta[1]
        zs = sg.freq_shift(z0, torch.full((len(pk),), dk, device=dev))
        ta_s = sg.spectrum_db(sg.freq_shift(torch.from_numpy(ds.iq(ds.cell(A, r, D["enroll_day"])[: a["listen_max"]])).to(dev),
                                            torch.full((min(a["listen_max"], ds.n_cell(A, r, D["enroll_day"])),), dk, device=dev))).mean(0)
        gain = tv[0] - ta_s
        floor = (ta_s[noise_bins].mean() - ta_s) * inband
        forged = {
            "no attack": z0,
            "shift": zs,
            "shift+exact": sg.bin_gain(zs, gain[None, :].expand(len(pk), -1)),
            "shift+band": sg.bin_gain(zs, (torch.maximum(gain.clamp(-a["gain_clip_db"], a["gain_clip_db"]) * inband, floor) * inband)[None, :].expand(len(pk), -1)),
        }
        T = [plan.template_idx(variant, V, r)] * len(pk)
        rxv = np.full(len(pk), r)
        for lv, z in forged.items():
            c = sg.unit_power(z).cpu().numpy().astype(np.complex64)
            ok = qcheck.passes_complex(c, rxv)
            passed[pname][lv].append(ok)
            hw = hw_raw(c, raw_power=pw)
            vecs = {n: v.embed_new(c, rxv, hw)[:, None, :] for n, v in views.items()}
            for sname, sysm in systems.items():
                fam = [fm.scores(T, new_vecs=vecs) for fm in sysm.families]
                s = sysm.combine(fam)
                acc[sname][pname][lv].append(np.c_[s, ok, np.full(len(s), V)])
    out = {"jobs": len(jobs), "pass_rate": {}, "systems": {}}
    for p in prx:
        out["pass_rate"][p] = {lv: float(np.concatenate(v).mean()) if v else float("nan") for lv, v in passed[p].items()}
    for sname in systems:
        thr = thresholds[sname]
        res = {}
        for p in prx:
            res[p] = {}
            for lv in LEVELS:
                if not acc[sname][p][lv]:
                    continue
                arr = np.concatenate(acc[sname][p][lv])
                s, ok = arr[:, 0], arr[:, 1] > 0.5
                g = genuine[sname][p]
                res[p][lv] = {
                    "accepted_at_1%FAR_threshold": float((s[ok] >= thr["0.01"]).mean()) if ok.any() else float("nan"),
                    "accepted_at_0.1%FAR_threshold": float((s[ok] >= thr["0.001"]).mean()) if ok.any() else float("nan"),
                    "accepted_one_try": float(((s >= thr["0.01"]) & ok).mean()),
                    "EER_genuine_vs_forged": eer(np.r_[np.ones(len(g)), np.zeros(ok.sum())], np.r_[g, s[ok]]) if ok.any() else float("nan"),
                    "n": int(len(s)),
                }
        strongest = [res[p][lv]["accepted_at_1%FAR_threshold"] for p in prx for lv in ("shift+exact", "shift+band") if lv in res[p]]
        res["strongest_accept"] = float(np.nanmax([np.mean([res[p][lv]["accepted_at_1%FAR_threshold"] for p in prx if lv in res[p]])
                                                   for lv in ("shift+exact", "shift+band")])) if strongest else float("nan")
        if groups:
            res["by_group"] = {}
            for g, ids in groups.items():
                per_lv = {}
                for lv in ("shift+exact", "shift+band"):
                    vals = []
                    for p in prx:
                        if not acc[sname][p][lv]:
                            continue
                        arr = np.concatenate(acc[sname][p][lv])
                        sel = np.isin(arr[:, 2].astype(np.int64), np.asarray(ids, np.int64)) & (arr[:, 1] > 0.5)
                        if sel.any():
                            vals.append(float((arr[sel, 0] >= thr["0.01"]).mean()))
                    per_lv[lv] = float(np.mean(vals)) if vals else float("nan")
                fin = [v for v in per_lv.values() if np.isfinite(v)]
                res["by_group"][g] = {**per_lv, "strongest_accept": float(max(fin)) if fin else float("nan")}
        out["systems"][sname] = res
    return out
