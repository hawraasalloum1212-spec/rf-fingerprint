"""A small synthetic WiSig-like dataset for the tests and the local smoke run (no real data needed).

Each packet is a periodic preamble (period 20 samples, like the 802.11 short training field) seen through the
transmitter's impairments (CFO, IQ imbalance, DC offset, a small filter), a receiver filter and noise. Devices are
separable but not trivially, so the pipeline's numbers move in the expected direction.
"""
from __future__ import annotations

import numpy as np

from .data import write_cache
from .features import compute_hw_for_dataset

L = 256


def make_synthetic(cache_dir, n_tx=40, n_rx=8, n_days=4, per_cell=60, seed=0):
    rng = np.random.default_rng(seed)
    base = np.exp(2j * np.pi * rng.random(20))
    pre = np.tile(base, L // 20 + 1)[:L]
    dev = {"cfo": rng.normal(0, 30e3, n_tx), "g": 1 + rng.normal(0, 0.05, n_tx), "ph": rng.normal(0, 0.05, n_tx),
           "dc": rng.normal(0, 0.05, n_tx) + 1j * rng.normal(0, 0.05, n_tx), "h": rng.normal(0, 0.15, (n_tx, 3)) + 1j * rng.normal(0, 0.15, (n_tx, 3))}
    rxh = rng.normal(0, 0.2, (n_rx, 3)) + 1j * rng.normal(0, 0.2, (n_rx, 3))
    n = np.arange(L)
    X, tx, rx, day, k = [], [], [], [], []
    for t in range(n_tx):
        for r in range(n_rx):
            for d in range(n_days):
                m = per_cell
                drift = rng.normal(0, 2e3)
                cfo = dev["cfo"][t] + drift + rng.normal(0, 500, m)
                c = pre[None, :] * np.exp(2j * np.pi * cfo[:, None] * n[None, :] / 25e6) * np.exp(2j * np.pi * rng.random((m, 1)))
                c = np.stack([np.convolve(row, np.r_[1, dev["h"][t]], "same") for row in c])
                c = dev["g"][t] * c.real + 1j * (c.imag * np.cos(dev["ph"][t]) + c.real * np.sin(dev["ph"][t])) + dev["dc"][t]
                c = np.stack([np.convolve(row, np.r_[1, rxh[r]], "same") for row in c])
                snr = 10 ** (rng.uniform(15, 30, (m, 1)) / 10)
                c = c + (rng.standard_normal(c.shape) + 1j * rng.standard_normal(c.shape)) * np.sqrt(1 / snr / 2)
                c *= 0.1 * rng.uniform(0.5, 2.0)
                X.append(np.stack([c.real, c.imag], -1).astype(np.float32))
                tx.append(np.full(m, t)); rx.append(np.full(m, r)); day.append(np.full(m, d)); k.append(np.arange(m))
    names_tx = [f"tx{t}" for t in range(n_tx)]
    names_rx = [f"{r}-{r}" for r in range(n_rx)]
    dates = ["2021_03_01", "2021_03_08", "2021_03_15", "2021_03_23"][:n_days]
    cdir = write_cache(cache_dir, np.concatenate(X), np.concatenate(tx), np.concatenate(rx), np.concatenate(day), np.concatenate(k),
                       names_tx, names_rx, dates, source="synthetic")
    from .data import load_dataset

    ds = load_dataset(cdir, need_hw=False)
    np.save(cdir / "hw.npy", compute_hw_for_dataset(ds))
    return cdir
