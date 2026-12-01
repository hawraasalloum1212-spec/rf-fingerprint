"""Signal operations in torch (GPU): power normalisation, phase and noise, multipath channels, spectra, CFO, filters."""
from __future__ import annotations

import math

import numpy as np
import torch

FS = 25e6
TGN_RMS_NS = (0.0, 15.0, 30.0, 50.0, 100.0, 150.0)   # IEEE 802.11n TGn models A to F (Erceg et al., 2004)
TAP_NS = 10.0
FADE_CAP_DB = 40.0


def to_complex(x: torch.Tensor) -> torch.Tensor:
    """(B, L, 2) float -> (B, L) complex."""
    return torch.complex(x[..., 0].float(), x[..., 1].float())


def unit_power(c: torch.Tensor) -> torch.Tensor:
    return c / torch.sqrt((c.abs() ** 2).mean(1, keepdim=True) + 1e-20)


def iq_channels(c: torch.Tensor) -> torch.Tensor:
    """(B, L) complex -> (B, 2, L) float, unit power (network input)."""
    c = unit_power(c)
    return torch.stack([c.real, c.imag], 1).float()


def random_phase(c: torch.Tensor) -> torch.Tensor:
    th = 2 * math.pi * torch.rand(c.shape[0], 1, device=c.device)
    return c * torch.polar(torch.ones_like(th), th)


def awgn(c: torch.Tensor, snr_lo: float = 20.0, snr_hi: float = 40.0, generator=None) -> torch.Tensor:
    snr = snr_lo + (snr_hi - snr_lo) * torch.rand(c.shape[0], 1, device=c.device, generator=generator)
    var = (c.abs() ** 2).mean(1, keepdim=True) / 10 ** (snr / 10)
    n = torch.complex(torch.randn(c.shape, device=c.device, generator=generator), torch.randn(c.shape, device=c.device, generator=generator))
    return c + n * torch.sqrt(var / 2)


def awgn_fixed(c: torch.Tensor, snr_db: torch.Tensor, generator=None) -> torch.Tensor:
    var = (c.abs() ** 2).mean(1) / 10 ** (snr_db / 10)
    n = torch.complex(torch.randn(c.shape, device=c.device, generator=generator), torch.randn(c.shape, device=c.device, generator=generator))
    return c + n * torch.sqrt(var / 2)[:, None]


def _tap_power(n: int, device, n_taps: int) -> torch.Tensor:
    tau = torch.as_tensor(TGN_RMS_NS, device=device)[torch.randint(len(TGN_RMS_NS), (n,), device=device)][:, None]
    t = torch.arange(n_taps, device=device, dtype=torch.float32)[None, :] * TAP_NS
    pw = torch.exp(-t / tau.clamp_min(1e-3)) * (t <= 10 * tau).float()
    return pw / pw.sum(1, keepdim=True)


def tgn_channel(c: torch.Tensor, p: float = 1.0) -> torch.Tensor:
    """Pass packets through random TGn multipath channels (Hawraa nb 10; fades capped at 40 dB)."""
    B, L = c.shape
    n_taps = int(round(10 * max(TGN_RMS_NS) / TAP_NS)) + 1
    nfft = 512
    f = torch.fft.fftfreq(nfft, d=1 / FS).to(c.device)
    t = torch.arange(n_taps, device=c.device, dtype=torch.float32) * TAP_NS * 1e-9
    E = torch.exp(-2j * math.pi * f[None, :] * t[:, None]).to(torch.complex64)
    pw = _tap_power(B, c.device, n_taps)
    taps = torch.complex(torch.randn_like(pw), torch.randn_like(pw)) * torch.sqrt(pw / 2)
    H = taps @ E
    H = H / torch.sqrt((H.abs() ** 2).mean(1, keepdim=True) + 1e-12)
    mag = H.abs().clamp_min(10 ** (-FADE_CAP_DB / 20))
    H = H / (H.abs() + 1e-12) * mag
    y = torch.fft.ifft(torch.fft.fft(c, n=nfft, dim=1) * H, dim=1)[:, :L]
    keep = torch.rand(B, 1, device=c.device) < p
    return torch.where(keep, y, c)


def spectrum_db(c: torch.Tensor) -> torch.Tensor:
    """Log power spectrum (dB, DC in the middle) of unit-power packets."""
    X = torch.fft.fftshift(torch.fft.fft(unit_power(c), dim=1), dim=1)
    return 10 * torch.log10(X.abs() ** 2 + 1e-6)


def channel_db(n: int, L: int, device) -> torch.Tensor:
    """10 log10 |H(f)|^2 of n random multipath channels on the shifted frequency axis (Zahraa nb 27)."""
    n_taps = int(math.ceil(10 * max(TGN_RMS_NS) / TAP_NS)) + 1
    f = torch.fft.fftshift(torch.fft.fftfreq(L, 1 / FS)).to(device)
    t = torch.arange(n_taps, device=device, dtype=torch.float32) * TAP_NS * 1e-9
    E = torch.polar(torch.ones(n_taps, L, device=device), -2 * math.pi * t[:, None] * f[None, :])
    pw = _tap_power(n, device, n_taps)
    h = torch.complex(torch.randn(n, n_taps, device=device), torch.randn(n, n_taps, device=device)) * torch.sqrt(pw / 2)
    p = (h @ E).abs() ** 2
    p = p / p.mean(1, keepdim=True)
    return 10 * torch.log10(p + 1e-4)


def cfo_khz(c: torch.Tensor, lag: int = 20, stf_end: int = 200) -> torch.Tensor:
    z = (c[:, lag:stf_end] * torch.conj(c[:, :stf_end - lag])).sum(1)
    return torch.angle(z) * FS / (2 * math.pi * lag) / 1e3


def freq_shift(c: torch.Tensor, f_khz: torch.Tensor) -> torch.Tensor:
    n = torch.arange(c.shape[1], device=c.device, dtype=torch.float32)
    ph = 2 * math.pi * 1e3 * f_khz[:, None].float() * n[None, :] / FS
    return c * torch.polar(torch.ones_like(ph), ph)


def bin_gain(c: torch.Tensor, gain_db: torch.Tensor) -> torch.Tensor:
    """Apply a gain per FFT bin (dB, shifted axis) to packets c (circular filter, the 'exact' copy of nb 41 to 53)."""
    X = torch.fft.fftshift(torch.fft.fft(c, dim=1), dim=1) * torch.pow(10.0, gain_db / 20)
    return torch.fft.ifft(torch.fft.ifftshift(X, dim=1), dim=1)


def band_mask(L: int, lo_mhz: float, hi_mhz: float, device) -> torch.Tensor:
    f = torch.fft.fftshift(torch.fft.fftfreq(L, 1 / FS)).to(device) / 1e6
    return (f >= lo_mhz) & (f < hi_mhz)


def freq_axis_mhz(L: int) -> np.ndarray:
    return np.fft.fftshift(np.fft.fftfreq(L, 1 / FS)) / 1e6
