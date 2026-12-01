"""Networks.

CrnnHW   Hawraa nb 11 to 20: ResNet front end on raw IQ (256 samples -> 64 steps), bidirectional LSTM, attention and max
         pooling, fused with an MLP on the 94 hardware measurements. 0.74 M parameters (with the hardware branch).
SpecCNN  Zahraa nb 08 to 50: two convolutions and dense layers on the standardised log spectrum (256 bins).
OracleCNN  literature comparator in the style of Sankhe et al. (INFOCOM 2019): two convolutions and two dense layers on
         raw IQ, trained as a plain softmax classifier.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

L = 256


class RBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 5, stride, 2, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 5, 1, 2, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.sc = None if (cin == cout and stride == 1) else nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout))

    def forward(self, x):
        o = F.relu(self.b1(self.c1(x)))
        o = self.b2(self.c2(o))
        return F.relu(o + (x if self.sc is None else self.sc(x)))


class CrnnHW(nn.Module):
    def __init__(self, n_feat: int = 94, use_hw: bool = True, hid: int = 128, emb: int = 128, feat_drop: float = 0.2,
                 widths=(45, 91, 128)):
        super().__init__()
        w1, w2, w3 = widths
        self.use_hw = use_hw
        self.feat_drop = feat_drop
        self.stem = nn.Sequential(nn.Conv1d(2, w1, 7, 1, 3, bias=False), nn.BatchNorm1d(w1), nn.ReLU())
        self.body = nn.Sequential(RBlock(w1, w1, 1), RBlock(w1, w2, 2), RBlock(w2, w3, 2))
        self.lstm = nn.LSTM(w3, hid, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * hid, 1)
        self.seq_fc = nn.Sequential(nn.Linear(4 * hid, 256), nn.BatchNorm1d(256), nn.GELU())
        if use_hw:
            self.fmlp = nn.Sequential(nn.Linear(n_feat, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.1),
                                      nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU())
        self.fc = nn.Linear(256 + (128 if use_hw else 0), emb)
        self.neck = nn.BatchNorm1d(emb)

    def forward(self, x, f=None):
        """x: (B, 2, 256) unit-power IQ; f: (B, n_feat) normalised hardware measurements."""
        h = self.body(self.stem(x)).transpose(1, 2)
        with torch.autocast(device_type="cuda", enabled=False):
            o, _ = self.lstm(h.float())
            a = torch.softmax(self.att(o), 1)
            z = torch.cat([(a * o).sum(1), o.amax(1)], 1)
        h = self.seq_fc(z)
        if self.use_hw:
            g = self.fmlp(f)
            if self.training and self.feat_drop > 0:
                g = g * (torch.rand(g.shape[0], 1, device=g.device) > self.feat_drop).float()
            h = torch.cat([h.float(), g.float()], 1)
        return self.neck(self.fc(h.float()))


class SpecCNN(nn.Module):
    def __init__(self, emb: int = 128, length: int = L):
        super().__init__()
        self.features = nn.Sequential(nn.Conv1d(1, 50, 7, padding=3), nn.ReLU(), nn.Conv1d(50, 50, 7, padding=3), nn.ReLU())
        self.body = nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.Linear(50 * length, 256), nn.ReLU(), nn.Dropout(0.5))
        self.out = nn.Linear(256, emb)

    def forward(self, x, f=None):
        """x: (B, 1, 256) standardised log spectrum."""
        return self.out(self.body(self.features(x)))


class OracleCNN(nn.Module):
    def __init__(self, n_classes: int, emb: int = 80, length: int = L):
        super().__init__()
        self.features = nn.Sequential(nn.Conv1d(2, 50, 7, padding=3), nn.ReLU(), nn.Conv1d(50, 50, 7, padding=3), nn.ReLU())
        self.body = nn.Sequential(nn.Flatten(), nn.Linear(50 * length, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, emb), nn.ReLU())
        self.head = nn.Linear(emb, n_classes)

    def forward(self, x, f=None):
        return self.body(self.features(x))


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
