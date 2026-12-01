"""Losses: ArcFace (Hawraa), supervised contrastive with receiver-matched negatives (Hawraa nb 08) and with
cross-day positives (Zahraa nb 37)."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def arc_logits(emb, W, labels, s: float, m: float):
    cos = F.linear(F.normalize(emb), F.normalize(W)).clamp(-1 + 1e-7, 1 - 1e-7)
    if labels is None or m == 0:
        return s * cos
    sin = torch.sqrt(1 - cos ** 2)
    phi = cos * math.cos(m) - sin * math.sin(m)
    phi = torch.where(cos > math.cos(math.pi - m), phi, cos - math.sin(math.pi - m) * m)
    oh = F.one_hot(labels, cos.shape[1]).bool()
    return s * torch.where(oh, phi, cos)


def masked_supcon(z, y, grp, tau: float):
    """Positives: same device anywhere in the batch. Negatives: other devices of the SAME receiver-day group, so the
    receiver and the channel cannot separate them (Hawraa nb 08)."""
    B = z.shape[0]
    sim = (z @ z.T) / tau
    eye = torch.eye(B, dtype=torch.bool, device=z.device)
    pos = (y[:, None] == y[None, :]) & ~eye
    neg = (grp[:, None] == grp[None, :]) & (y[:, None] != y[None, :])
    lse_neg = torch.logsumexp(sim.masked_fill(~neg, float("-inf")), 1)
    lp = sim - torch.logaddexp(sim, lse_neg[:, None])
    npos = pos.sum(1)
    per = -(lp * pos).sum(1) / npos.clamp_min(1)
    return per[npos > 0].mean()


def cross_day_supcon(z, y, day, tau: float):
    """Positives: the same device on ANOTHER day; all other packets in the denominator (Zahraa nb 37)."""
    sim = z @ z.T / tau
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    pos = (y[:, None] == y[None, :]) & ~eye & (day[:, None] != day[None, :])
    sim = sim.masked_fill(eye, -1e4)
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    has = pos.any(1)
    return -((logp * pos).sum(1)[has] / pos.sum(1)[has]).mean()
