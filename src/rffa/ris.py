"""Reconfigurable intelligent surface (RIS) emulation with measured BRISC responses (Zahraa nb 04, 05, 15, 68).

The BRISC dataset measured the channel through an RIS for many configurations (242 subcarriers, 312.5 kHz spacing).
64 contiguous subcarriers (20 MHz) of each configuration, relative to a reference, become a 40-tap filter. Conditions:
    none       no RIS
    shape      a random codebook configuration, its spectral shape only (power kept)
    random     a random configuration, shape and strength (the SNR moves by its gain)
    strongest  the adaptive RIS: the configuration of the codebook with the largest gain
White noise is added at a fixed SNR (20, 10, 0 dB) before the RIS gain. The RIS acts on the tested packets only.
"""
from __future__ import annotations

import numpy as np
import torch

FS = 25e6
CONDITIONS = ["none", "shape", "random", "strongest"]


class RISBank:
    def __init__(self, path, cfg, L=256, seed=0):
        r = cfg["ris"]
        z = np.load(path)
        H_all = (z["H_k"] / z["H_ref"]).astype(np.complex64)
        H = H_all[:, slice(*r["subcarrier_slice"])]
        n_conf, n_sub = H.shape
        f_sub = (np.arange(n_sub) - (n_sub - 1) / 2) * r["subcarrier_spacing"]
        f_fft = np.fft.fftfreq(L, 1 / FS)
        mag, ph = np.abs(H), np.unwrap(np.angle(H), axis=1)
        Hf = np.stack([np.interp(f_fft, f_sub, m) for m in mag]) * np.exp(1j * np.stack([np.interp(f_fft, f_sub, p) for p in ph]))
        h_full = np.roll(np.fft.ifft(Hf, axis=1), r["pre_taps"], axis=1)
        h = h_full[:, : r["taps"]]
        self.energy_kept = float(np.median((np.abs(h) ** 2).sum(1) / (np.abs(h_full) ** 2).sum(1)))
        h = h / np.sqrt((np.abs(h) ** 2).sum(1, keepdims=True))
        G = np.mean(np.abs(H) ** 2, axis=1)
        self.gain_db = (10 * np.log10(G / G.mean())).astype(np.float32)
        rng = np.random.default_rng(seed)
        self.codebook = np.sort(rng.choice(n_conf, min(r["codebook_size"], n_conf), replace=False))
        self.strong = int(self.codebook[np.argmax(self.gain_db[self.codebook])])
        self.h, self.pre, self.L = h.astype(np.complex64), r["pre_taps"], L
        self.n_conf = n_conf

    def describe(self) -> dict:
        g = self.gain_db[self.codebook]
        return {"configurations": self.n_conf, "codebook": len(self.codebook), "gain_db_min": float(g.min()), "gain_db_max": float(g.max()),
                "gain_db_median": float(np.median(g)), "strongest": self.strong, "strongest_gain_db": float(self.gain_db[self.strong]),
                "energy_kept_in_taps": self.energy_kept}

    def apply(self, c: np.ndarray, condition: str, snr_db: float | None, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        n = len(c)
        if condition == "none":
            y, g = c, np.zeros(n)
        else:
            cfg_idx = np.full(n, self.strong) if condition == "strongest" else rng.choice(self.codebook, n)
            nfft = int(2 ** np.ceil(np.log2(self.L + self.h.shape[1] - 1)))
            Y = np.fft.fft(c, nfft, axis=1) * np.fft.fft(self.h[cfg_idx], nfft, axis=1)
            y = np.fft.ifft(Y, axis=1)[:, self.pre:self.pre + self.L]
            g = self.gain_db[cfg_idx] if condition in ("random", "strongest") else np.zeros(n)
        if snr_db is not None:
            rho = snr_db + g
            var = (np.abs(y) ** 2).mean(1) / 10 ** (rho / 10)
            noise = (rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape)) * np.sqrt(var / 2)[:, None]
            y = y + noise
        return y.astype(np.complex64)
