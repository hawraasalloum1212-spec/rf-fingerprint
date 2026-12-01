"""Training of the three network families and the Encoder that turns packets into embeddings."""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import signal as sg
from .features import N_HW, HWNormalizer
from .losses import arc_logits, cross_day_supcon, masked_supcon
from .metrics import eer
from .models import CrnnHW, OracleCNN, SpecCNN, n_params


def get_device(cfg) -> torch.device:
    want = cfg["training"].get("device", "cuda")
    return torch.device("cuda" if (want == "cuda" and torch.cuda.is_available()) else "cpu")


def _amp(dev):
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev.type == "cuda")


def l2n(a):
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)


# ---------------------------------------------------------------------- encoder
class Encoder:
    """A trained network plus everything needed to embed new packets (normalisers)."""

    def __init__(self, kind: str, net: nn.Module, dev, hw_norm: HWNormalizer | None = None, spec_norm=None, meta=None):
        self.kind, self.net, self.dev = kind, net.to(dev).eval(), dev
        self.hw_norm, self.spec_norm = hw_norm, spec_norm
        self.meta = meta or {}
        self.center = kind == "crnn"            # receiver centering: CRNN as Hawraa; the spectrum CNN as Zahraa (none)

    def _inputs(self, c: torch.Tensor):
        if self.kind == "spec":
            mu, sd = self.spec_norm
            return ((sg.spectrum_db(c) - mu) / sd)[:, None, :].float()
        return sg.iq_channels(c)

    @torch.no_grad()
    def embed_complex(self, c: np.ndarray, rx: np.ndarray, hw: np.ndarray | None = None, bs: int = 4096) -> np.ndarray:
        """c: complex (n, L); rx: receiver of each packet; hw: raw hardware measurements (needed by the CRNN)."""
        self.net.eval()
        out = []
        for s in range(0, len(c), bs):
            cc = torch.from_numpy(np.ascontiguousarray(c[s:s + bs])).to(self.dev)
            x = self._inputs(cc)
            f = None
            if self.kind == "crnn" and self.net.use_hw:
                f = torch.from_numpy(self.hw_norm.transform(hw[s:s + bs], rx[s:s + bs])).to(self.dev)
            with _amp(self.dev):
                e = self.net(x, f)
            out.append(e.float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.meta.get("emb", 128)), np.float32)

    def embed_dataset(self, ds, idx, bs: int = 4096) -> np.ndarray:
        idx = np.asarray(idx)
        out = []
        for s in range(0, len(idx), 32768):
            ii = idx[s:s + 32768]
            hw = np.asarray(ds.hw[ii]) if (self.kind == "crnn" and ds.hw is not None) else None
            out.append(self.embed_complex(ds.iq(ii), ds.rx[ii], hw, bs))
        return np.concatenate(out) if out else np.zeros((0, 128), np.float32)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"kind": self.kind, "state": self.net.state_dict(), "meta": self.meta,
                    "hw_norm": self.hw_norm.state() if self.hw_norm else None,
                    "spec_norm": [t.cpu() for t in self.spec_norm] if self.spec_norm is not None else None}, path)

    @staticmethod
    def load(path, dev):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = ck["meta"]
        if ck["kind"] == "crnn":
            net = CrnnHW(n_feat=N_HW, use_hw=m["use_hw"], hid=m["hid"], emb=m["emb"])
        elif ck["kind"] == "spec":
            net = SpecCNN(emb=m["emb"])
        else:
            net = OracleCNN(n_classes=m["n_classes"])
        net.load_state_dict(ck["state"])
        hw = HWNormalizer.from_state(ck["hw_norm"]) if ck["hw_norm"] else None
        sn = tuple(t.to(dev) for t in ck["spec_norm"]) if ck["spec_norm"] is not None else None
        return Encoder(ck["kind"], net, dev, hw, sn, m)


def fit_hw_normalizer(ds, ref_idx) -> HWNormalizer:
    ref_idx = np.sort(ref_idx)
    return HWNormalizer().fit(np.asarray(ds.hw[ref_idx]), ds.rx[ref_idx], len(ds.rx_names))


# ---------------------------------------------------------------------- stage-1 validation (epoch selection)
def val_eer(enc: Encoder, ds, val: dict, ref_idx: np.ndarray) -> float:
    E = {}
    need = np.unique(np.concatenate(list(val["enroll"].values()) + [val["q"], ref_idx]))
    emb = enc.embed_dataset(ds, need)
    pos = {int(i): j for j, i in enumerate(need)}
    if enc.center:
        rxm = np.zeros((len(ds.rx_names), emb.shape[1]), np.float32)
        for r in np.unique(ds.rx[ref_idx]):
            rows = [pos[int(i)] for i in ref_idx[ds.rx[ref_idx] == r]]
            rxm[r] = emb[rows].mean(0)
        emb = emb - rxm[ds.rx[need]]
    emb = l2n(emb)
    T = {d: l2n(emb[[pos[int(i)] for i in ii]].mean(0)) for d, ii in val["enroll"].items()}
    q = emb[[pos[int(i)] for i in val["q"]]]
    s = np.array([q[i] @ T[int(c)] for i, c in enumerate(val["claim"])])
    return eer(val["label"], s)


@torch.no_grad()
def ema_update(ema, net, d):
    for pe, pn in zip(ema.parameters(), net.parameters()):
        pe.mul_(d).add_(pn.detach(), alpha=1 - d)
    for be, bn in zip(ema.buffers(), net.buffers()):
        if be.dtype.is_floating_point:
            be.mul_(d).add_(bn, alpha=1 - d)
        else:
            be.copy_(bn)


# ---------------------------------------------------------------------- CRNN with hardware branch (Hawraa)
def train_crnn(ds, idx, devs, cfg, seed: int, hw_norm: HWNormalizer, val=None, ref_idx=None, stop_at=None, tag="crnn", log=print):
    hp = cfg["training"]["crnn"]
    dev = get_device(cfg)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 7)
    idx = np.sort(idx)
    d2c = -np.ones(len(ds.tx_names), np.int64)
    d2c[devs] = np.arange(len(devs))
    rxs = np.unique(ds.rx[idx])
    r2c = -np.ones(len(ds.rx_names), np.int64)
    r2c[rxs] = np.arange(len(rxs))
    ud = np.unique(ds.day[idx])
    dmap = -np.ones(64, np.int64)
    dmap[ud] = np.arange(len(ud))
    n, n_cls, nR, nD = len(idx), len(devs), len(rxs), len(ud)
    Xtr = torch.from_numpy(np.asarray(ds.X[idx], np.float32)).to(dev)
    Ftr = torch.from_numpy(hw_norm.transform(np.asarray(ds.hw[idx]), ds.rx[idx])).to(dev)
    dloc, rloc = d2c[ds.tx[idx]], r2c[ds.rx[idx]]
    assert (dloc >= 0).all(), "a training packet belongs to a device outside the training set"
    ydev = torch.from_numpy(dloc).to(dev)
    cell = (dloc * nR + rloc) * nD + dmap[ds.day[idx]]
    order = np.argsort(cell, kind="stable")
    cs = cell[order]
    allc = np.arange(n_cls * nR * nD)
    start = np.searchsorted(cs, allc)
    cnt = np.searchsorted(cs, allc, side="right") - start
    cls = np.arange(n_cls)
    P, M = hp["batch_devices"], hp["packets_per_device"]
    batch = P * M * 2

    def sample_grouped():
        ok = np.zeros(0, np.int64)
        for _ in range(50):
            rA, dA = int(rng.integers(nR)), int(rng.integers(nD))
            if nR > 1 and rng.random() < 0.8:
                rB, dB = (rA + int(rng.integers(1, nR))) % nR, int(rng.integers(nD))
            else:
                rB, dB = rA, (dA + 1) % nD
            cA, cB = (cls * nR + rA) * nD + dA, (cls * nR + rB) * nD + dB
            ok = np.flatnonzero((cnt[cA] > 0) & (cnt[cB] > 0))
            if len(ok) >= 16:
                break
        sel = rng.choice(ok, min(P, len(ok)), replace=False)
        parts = []
        for c in (cA[sel], cB[sel]):
            j = start[c][:, None] + (rng.random((len(sel), M)) * cnt[c][:, None]).astype(np.int64)
            parts.append(order[j].ravel())
        return np.concatenate(parts), np.repeat([0, 1], len(sel) * M)

    def sample_random():
        pos = rng.integers(n, size=batch)
        return pos, np.zeros(batch, np.int64)

    sampler = sample_grouped if hp["grouped"] else sample_random
    net = CrnnHW(n_feat=N_HW, use_hw=hp["use_hw"], hid=hp["hid"], emb=hp["emb"], feat_drop=hp["feat_drop"]).to(dev)
    ema = copy.deepcopy(net)
    for p in ema.parameters():
        p.requires_grad_(False)
    W = nn.Parameter(torch.randn(n_cls, hp["emb"], device=dev) * 0.01)
    opt = torch.optim.AdamW(list(net.parameters()) + [W], lr=hp["lr"], weight_decay=hp["weight_decay"])
    steps = max(1, n // batch)
    epochs = hp["epochs"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=hp["lr"], total_steps=epochs * steps, pct_start=hp["pct_start"])
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    meta = {"use_hw": hp["use_hw"], "hid": hp["hid"], "emb": hp["emb"], "seed": seed, "n_train": int(n), "devices": int(n_cls),
            "receivers": int(nR), "params": n_params(net), "tgn": hp["tgn"], "grouped": hp["grouped"]}
    log(f"[{tag}] {meta['params'] / 1e6:.2f} M parameters | {n} packets | {n_cls} devices | {nR} receivers | {steps} steps/epoch")
    best, best_ep, best_state, hist, step = 9.0, epochs, None, [], 0
    for ep in range(epochs):
        net.train()
        t0 = time.time()
        m_ep = hp["arc_m"] * min(1.0, (ep + 1) / 3)
        tot = 0.0
        for _ in range(steps):
            pos, grp = sampler()
            ib = torch.from_numpy(pos).to(dev)
            g = torch.from_numpy(grp).to(dev)
            yb = ydev[ib]
            c = sg.unit_power(sg.to_complex(Xtr[ib]))
            if hp["tgn"]:
                c = sg.unit_power(sg.tgn_channel(c))
            c = sg.awgn(sg.random_phase(c), 20, 40)
            x = sg.iq_channels(c)
            f = Ftr[ib] + 0.1 * torch.randn(len(ib), Ftr.shape[1], device=dev)
            with _amp(dev):
                emb = net(x, f)
            emb = emb.float()
            loss = F.cross_entropy(arc_logits(emb, W, yb, hp["arc_s"], m_ep), yb)
            loss = loss + hp["supcon_w"] * masked_supcon(F.normalize(emb), yb, g, hp["supcon_tau"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema_update(ema, net, min(hp["ema"], (1 + step) / (10 + step)))
            step += 1
            tot += float(loss.detach())
        row = {"epoch": ep + 1, "loss": tot / steps, "secs": time.time() - t0}
        if val is not None and ep + 1 >= hp["val_from"]:
            e = val_eer(Encoder("crnn", ema, dev, hw_norm, meta=meta), ds, val, ref_idx)
            row["val_eer"] = e
            if e < best:
                best, best_ep = e, ep + 1
                best_state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
        hist.append(row)
        log(f"[{tag}] epoch {ep + 1}/{epochs} | loss {row['loss']:.3f}" + (f" | validation EER {row['val_eer']:.4f}" if "val_eer" in row else "") +
            f" | {row['secs']:.0f} s")
        if stop_at is not None and ep + 1 == stop_at:
            break
    if best_state is not None:
        ema.load_state_dict(best_state)
        log(f"[{tag}] restored epoch {best_ep} (validation EER {best:.4f})")
    meta.update({"best_epoch": int(best_ep), "best_val_eer": float(best) if best < 9 else None, "history": hist})
    del Xtr, Ftr
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return Encoder("crnn", ema.eval(), dev, hw_norm, meta=meta)


# ---------------------------------------------------------------------- spectrum CNN (Zahraa)
def spec_norm_from(ds, idx, dev, n=50000, seed=0):
    rng = np.random.default_rng(seed)
    ii = np.sort(rng.choice(idx, min(n, len(idx)), replace=False))
    s = torch.cat([sg.spectrum_db(torch.from_numpy(ds.iq(ii[i:i + 8192])).to(dev)) for i in range(0, len(ii), 8192)])
    return s.mean(0), s.std(0) + 1e-6


def train_spec(ds, idx, devs, cfg, seed: int, tag="spec", log=print):
    hp = cfg["training"]["spec"]
    dev = get_device(cfg)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 7)
    idx = np.sort(idx)
    d2c = -np.ones(len(ds.tx_names), np.int64)
    d2c[devs] = np.arange(len(devs))
    y = d2c[ds.tx[idx]]
    assert (y >= 0).all()
    days = ds.day[idx]
    ud = np.unique(days)
    groups = {(c, d): np.flatnonzero((y == c) & (days == d)) for c in range(len(devs)) for d in ud}
    groups = {k: v for k, v in groups.items() if len(v)}
    dev_days = {c: [d for d in ud if (c, d) in groups] for c in range(len(devs))}
    multi = np.array([c for c, dd in dev_days.items() if len(dd) >= 2])
    norm = spec_norm_from(ds, idx, dev, seed=seed)
    Xtr = torch.from_numpy(np.asarray(ds.X[idx], np.float32)).to(dev)
    net = SpecCNN(emb=hp["emb"]).to(dev)
    W = nn.Parameter(torch.randn(len(devs), hp["emb"], device=dev) * 0.01)
    params = list(net.parameters()) + [W]
    opt = torch.optim.AdamW(params, lr=hp["lr"], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=hp["steps"])
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    meta = {"emb": hp["emb"], "seed": seed, "n_train": int(len(idx)), "devices": int(len(devs)), "params": n_params(net),
            "steps": hp["steps"]}
    log(f"[{tag}] {meta['params'] / 1e6:.2f} M parameters | {len(idx)} packets | {len(devs)} devices | {hp['steps']} steps")
    hist, t0, tot = [], time.time(), 0.0
    k = hp["per_day"]
    for step in range(1, hp["steps"] + 1):
        net.train()
        labs = rng.choice(multi, min(hp["tx_per_batch"], len(multi)), replace=False)
        pos, yy, dd = [], [], []
        for c in labs:
            d1, d2 = rng.choice(dev_days[c], 2, replace=False)
            for d in (d1, d2):
                g = groups[(c, d)]
                pos.append(g[rng.integers(len(g), size=k)])
                yy += [c] * k
                dd += [d] * k
        pos = torch.from_numpy(np.concatenate(pos)).to(dev)
        yb = torch.as_tensor(yy, device=dev)
        db = torch.as_tensor(dd, device=dev)
        s = sg.spectrum_db(sg.to_complex(Xtr[pos]))
        if hp["channel_aug"]:
            s = torch.maximum(s + sg.channel_db(len(s), s.shape[1], dev), s.min(dim=1, keepdim=True).values)
        x = ((s - norm[0]) / norm[1])[:, None, :].float()
        with _amp(dev):
            e = net(x)
        e = F.normalize(e.float(), dim=1)
        cos = F.linear(e, F.normalize(W, dim=1))
        loss = F.cross_entropy(hp["scale"] * cos, yb) + hp["supcon_w"] * cross_day_supcon(e, yb, db, hp["supcon_tau"])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(params, hp["clip"])
        scaler.step(opt)
        scaler.update()
        sched.step()
        tot += float(loss.detach())
        if step % max(1, hp["steps"] // 8) == 0:
            hist.append({"step": step, "loss": tot / max(1, hp["steps"] // 8), "secs": time.time() - t0})
            log(f"[{tag}] step {step}/{hp['steps']} | loss {hist[-1]['loss']:.3f} | {hist[-1]['secs']:.0f} s")
            tot = 0.0
    meta["history"] = hist
    del Xtr
    return Encoder("spec", net.eval(), dev, spec_norm=norm, meta=meta)


# ---------------------------------------------------------------------- ORACLE-style CNN (literature comparator)
def train_oracle(ds, idx, devs, cfg, seed: int, tag="oracle", log=print):
    hp = cfg["training"]["oracle"]
    dev = get_device(cfg)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 7)
    idx = np.sort(idx)
    d2c = -np.ones(len(ds.tx_names), np.int64)
    d2c[devs] = np.arange(len(devs))
    y = torch.from_numpy(d2c[ds.tx[idx]]).to(dev)
    Xtr = torch.from_numpy(np.asarray(ds.X[idx], np.float32)).to(dev)
    net = OracleCNN(n_classes=len(devs)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=hp["lr"])
    meta = {"n_classes": len(devs), "seed": seed, "params": n_params(net), "steps": hp["steps"]}
    t0 = time.time()
    for step in range(1, hp["steps"] + 1):
        net.train()
        b = torch.from_numpy(rng.integers(len(idx), size=hp["batch"])).to(dev)
        x = sg.iq_channels(sg.to_complex(Xtr[b]))
        loss = F.cross_entropy(net.head(net(x)), y[b])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % max(1, hp["steps"] // 6) == 0:
            log(f"[{tag}] step {step}/{hp['steps']} | loss {loss.item():.3f} | {time.time() - t0:.0f} s")
    del Xtr
    return Encoder("oracle", net.eval(), dev, meta=meta)
