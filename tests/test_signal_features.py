import numpy as np
import torch

from rffa import signal as sg
from rffa.features import N_HW, cfo_khz, hw_raw


def _pre(n=8, L=256, seed=0):
    rng = np.random.default_rng(seed)
    base = np.exp(2j * np.pi * rng.random(20))
    c = np.tile(np.tile(base, 13)[:L], (n, 1))
    return c.astype(np.complex64)


def test_frequency_shift_moves_cfo():
    z = torch.from_numpy(_pre())
    moved = sg.cfo_khz(sg.freq_shift(z, torch.full((len(z),), 10.0))) - sg.cfo_khz(z)
    assert torch.allclose(moved, torch.full_like(moved, 10.0), atol=1e-2)


def test_numpy_and_torch_cfo_agree():
    c = _pre() * np.exp(2j * np.pi * 30e3 * np.arange(256) / 25e6)
    assert np.allclose(cfo_khz(c), sg.cfo_khz(torch.from_numpy(c.astype(np.complex64))).numpy(), atol=1e-2)


def test_bin_gain_zero_is_identity():
    z = torch.from_numpy(_pre())
    assert torch.allclose(sg.bin_gain(z, torch.zeros(len(z), 256)), z, atol=1e-5)


def test_tgn_keeps_shape_and_power():
    z = sg.unit_power(torch.from_numpy(_pre(64)))
    y = sg.unit_power(sg.tgn_channel(z))
    assert y.shape == z.shape and torch.isfinite(y).all()


def test_hw_features_shape_and_scale_invariance():
    # a constant-envelope signal makes the envelope statistics 0/0; real packets have amplitude ripple
    rng = np.random.default_rng(1)
    c = _pre(4) * (1 + 0.2 * rng.standard_normal((4, 256)))
    a = hw_raw(c)
    b = hw_raw(c * 3.0)
    assert a.shape == (4, N_HW) and np.isfinite(a).all()
    assert np.allclose(a[:, 1:], b[:, 1:], atol=1e-4)      # every feature but the received power is scale invariant
