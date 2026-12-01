"""Packet quality check (Zahraa nb 48; made fair per receiver in Hawraa nb 29).

The quality of a packet is minus the rms distance of its standardised log spectrum to the average spectrum of the
reference traffic. A packet passes when its quality is at least the `rate`-th percentile of the reference packets, so
about `rate` percent of ordinary packets are refused and the device is asked to send again. Labels are never used.

mode = global : one reference (training packets), as Zahraa nb 48 / Hawraa nb 28
mode = per_rx : each receiver against its own unlabeled reference traffic, as Hawraa nb 29 (every receiver passes ~90 %)
mode = none   : every packet passes
"""
from __future__ import annotations

import numpy as np

from .features import log_spectrum


def _spec(ds_or_c, idx=None):
    c = ds_or_c.iq(idx) if idx is not None else ds_or_c
    return log_spectrum(c.astype(np.complex64))


class QualityCheck:
    def __init__(self, mode: str = "per_rx", rate: float = 10.0):
        assert mode in ("none", "global", "per_rx")
        self.mode, self.rate = mode, rate

    def fit(self, ds, ref_by_rx: dict, train_idx: np.ndarray | None = None, seed: int = 0):
        if self.mode == "none":
            return self
        if self.mode == "global":
            rng = np.random.default_rng(seed)
            ii = np.sort(rng.choice(train_idx, min(50000, len(train_idx)), replace=False))
            S = _spec(ds, ii)
            self.mu, self.sd = S.mean(0), S.std(0) + 1e-6
            q = -np.sqrt((((S - self.mu) / self.sd) ** 2).mean(1))
            self.lim = float(np.percentile(q, self.rate))
        else:
            self.stats = {}
            for r, ii in ref_by_rx.items():
                if len(ii) < 50:
                    continue
                S = _spec(ds, ii)
                mu, sd = S.mean(0), S.std(0) + 1e-6
                q = -np.sqrt((((S - mu) / sd) ** 2).mean(1))
                self.stats[int(r)] = (mu, sd, float(np.percentile(q, self.rate)))
        return self

    def passes_complex(self, c: np.ndarray, rx: np.ndarray) -> np.ndarray:
        if self.mode == "none":
            return np.ones(len(c), bool)
        S = _spec(c)
        if self.mode == "global":
            q = -np.sqrt((((S - self.mu) / self.sd) ** 2).mean(1))
            return q >= self.lim
        out = np.ones(len(c), bool)
        for r in np.unique(rx):
            m = rx == r
            if int(r) not in self.stats:
                continue
            mu, sd, lim = self.stats[int(r)]
            out[m] = -np.sqrt((((S[m] - mu) / sd) ** 2).mean(1)) >= lim
        return out

    def mask(self, ds, idx: np.ndarray, chunk: int = 50000) -> np.ndarray:
        """Full-length boolean mask: True where a packet of idx passes (packets outside idx are False)."""
        ok = np.zeros(ds.N, bool)
        idx = np.unique(idx)
        for s in range(0, len(idx), chunk):
            ii = idx[s:s + chunk]
            ok[ii] = self.passes_complex(ds.iq(ii), ds.rx[ii])
        return ok
