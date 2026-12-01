"""Hand-crafted hardware measurements (Hawraa nb 02, 03, 07) and the non-ML quantities (Zahraa nb 47).

hw_raw(c) returns 94 numbers per packet:
    18 waveform statistics + 64 PSD bins     (nb 02: "82 hand features")
    11 short-training-field measurements      (nb 07: CFO, LO leakage, noise floor, residual ripple ...)
    1  flag: the STF was found
They feed the hardware branch of the CRNN and the hand-crafted LDA baseline. They are centered per receiver
with unlabeled reference traffic (HWNormalizer), exactly as in the notebooks.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12
FS = 25e6
LAG = 20                      # STF period at 25 Msps
NB = 64                       # PSD bins kept

HAND_NAMES = ["log_power", "papr_db", "dc_rel", "dc_i", "dc_q", "iq_amp_ratio_db", "iq_corr", "env_cv", "env_skew", "env_kurt",
              "period_coh", "cfo_phase", "spec_centroid", "spec_spread", "spec_flatness", "edge_frac", "dcbin_frac", "spec_asym"]
STF_NAMES = ["cfo_khz", "dc_leak_db", "floor_inband_db", "floor_oob_db", "env_slope", "env_kurt_stf", "papr_stf_db",
             "resid_rms_all", "resid_rms_inner", "resid_rms_mid", "resid_rms_outer"]
N_HAND = len(HAND_NAMES) + NB          # 82
N_STF = len(STF_NAMES)                 # 11
N_HW = N_HAND + N_STF + 1              # 94


def hand_features(c: np.ndarray, raw_power: np.ndarray | None = None) -> np.ndarray:
    """18 statistics + 64 log-PSD bins per packet. c: complex (n, L). raw_power: mean power before normalisation."""
    c = c.astype(np.complex128)
    I, Q = c.real, c.imag
    p = np.abs(c) ** 2
    pm = p.mean(1) + EPS
    env = np.sqrt(p)
    f = []
    f.append(10 * np.log10(raw_power + EPS) if raw_power is not None else 10 * np.log10(pm))
    f.append(10 * np.log10(p.max(1) / pm + EPS))
    f.append(np.abs(c.mean(1)) / np.sqrt(pm))
    f.append(I.mean(1) / np.sqrt(pm))
    f.append(Q.mean(1) / np.sqrt(pm))
    sI, sQ = I.std(1) + EPS, Q.std(1) + EPS
    f.append(20 * np.log10(sI / sQ))
    f.append(((I - I.mean(1, keepdims=True)) * (Q - Q.mean(1, keepdims=True))).mean(1) / (sI * sQ))
    f.append(env.std(1) / (env.mean(1) + EPS))
    z = (env - env.mean(1, keepdims=True)) / (env.std(1, keepdims=True) + EPS)
    f.append((z ** 3).mean(1))
    f.append((z ** 4).mean(1))
    ac = (c[:, LAG:] * np.conj(c[:, :-LAG])).sum(1)
    f.append(np.abs(ac) / (p.sum(1) + EPS))
    f.append(np.angle(ac))
    S = np.abs(np.fft.fftshift(np.fft.fft(c, axis=1), axes=1)) ** 2
    S = S / (S.sum(1, keepdims=True) + EPS)
    n = S.shape[1]
    kk = np.arange(n) - n // 2
    cen = (S * kk).sum(1)
    f.append(cen)
    f.append(np.sqrt((S * (kk - cen[:, None]) ** 2).sum(1)))
    f.append(np.exp(np.mean(np.log(S + EPS), 1)) / (S.mean(1) + EPS))
    edge = int(0.1 * n)
    f.append(S[:, :edge].sum(1) + S[:, -edge:].sum(1))
    f.append(S[:, n // 2 - 2:n // 2 + 3].sum(1))
    f.append(S[:, :n // 2].sum(1) - S[:, n // 2 + 1:].sum(1))
    psd = np.log10(S.reshape(len(S), NB, -1).sum(2) + EPS)
    return np.concatenate([np.stack(f, 1), psd], 1)


# ---------------------------------------------------------------------- short training field (nb 07)
P = LAG
R_LEN = 100
NP_ = R_LEN // P
THR_M, MIN_RUN, W_M = 0.8, 40, 60
_S = np.sqrt(13 / 6) * np.array([0, 0, 1 + 1j, 0, 0, 0, -1 - 1j, 0, 0, 0, 1 + 1j, 0, 0, 0, -1 - 1j, 0, 0, 0, -1 - 1j, 0, 0, 0, 1 + 1j, 0, 0, 0, 0,
                                 0, 0, 0, -1 - 1j, 0, 0, 0, -1 - 1j, 0, 0, 0, 1 + 1j, 0, 0, 0, 1 + 1j, 0, 0, 0, 1 + 1j, 0, 0, 0, 1 + 1j, 0, 0])
MT_TONES = np.array([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6])
SM = _S[4 * MT_TONES + 26]
TB = (NP_ * MT_TONES) % R_LEN
_bins = np.arange(R_LEN)
_fb = np.where(_bins < R_LEN // 2, _bins, _bins - R_LEN)
_tone = np.zeros(R_LEN, bool)
_tone[TB] = True
_tone[0] = True
FL_IN = (~_tone) & (np.abs(_fb) <= 32)
FL_OOB = (~_tone) & (np.abs(_fb) >= 40)
_mm = MT_TONES / 6.0
_A = np.stack([np.ones(12), _mm, _mm ** 2], 1)
PM = _A @ np.linalg.pinv(_A)
_aM = np.abs(MT_TONES)
G1, G2, G3 = _aM <= 2, (_aM >= 3) & (_aM <= 4), _aM >= 5


def _stf_metric(c):
    p = c[:, P:] * np.conj(c[:, :-P])
    e = np.abs(c[:, P:]) ** 2
    cp = np.concatenate([np.zeros((len(c), 1), p.dtype), np.cumsum(p, 1)], 1)
    ce = np.concatenate([np.zeros((len(c), 1), e.dtype), np.cumsum(e, 1)], 1)
    return np.abs(cp[:, W_M:] - cp[:, :-W_M]) / (ce[:, W_M:] - ce[:, :-W_M] + EPS)


def detect_stf(c):
    L = c.shape[1]
    a = (_stf_metric(c) > THR_M).astype(np.int32)
    ca = np.concatenate([np.zeros((len(c), 1), np.int32), np.cumsum(a, 1)], 1)
    ok = (ca[:, MIN_RUN:] - ca[:, :-MIN_RUN]) == MIN_RUN
    has = ok.any(1)
    p0 = ok.argmax(1)
    valid = has & (p0 <= L - P - R_LEN)
    return np.where(valid, p0, 0), valid


def stf_features(c: np.ndarray):
    """11 STF measurements and the validity flag (nb 07)."""
    c = c.astype(np.complex128)
    p0, valid = detect_stf(c)
    y = np.take_along_axis(c, (p0 + P)[:, None] + np.arange(R_LEN)[None, :], 1)
    y = y / np.sqrt((np.abs(y) ** 2).mean(1, keepdims=True) + EPS)
    n = np.arange(R_LEN)
    cfo = np.angle((y[:, P:] * np.conj(y[:, :-P])).sum(1)) * FS / (2 * np.pi * P)
    Y = np.fft.fft(y * np.exp(-2j * np.pi * cfo[:, None] * n[None, :] / FS), axis=1) / R_LEN
    T = Y[:, TB]
    E = T / SM[None, :]
    Pw = np.abs(Y) ** 2
    tone_p = (np.abs(T) ** 2).mean(1) + 1e-20
    dc = 20 * np.log10(np.abs(Y[:, 0]) / (np.abs(T).mean(1) + EPS) + 1e-6)
    fl_in = 10 * np.log10(Pw[:, FL_IN].mean(1) / tone_p + EPS)
    fl_oob = 10 * np.log10(Pw[:, FL_OOB].mean(1) / tone_p + EPS)
    jj = np.array([0, 1, 2, 3, 4, 6, 7, 8, 9, 10])
    dl = np.angle((E[:, jj + 1] * np.conj(E[:, jj])).sum(1))
    E1 = E * np.exp(-1j * dl[:, None] * MT_TONES[None, :])
    E2 = E1 / (E1.mean(1, keepdims=True) + EPS)
    H = E2 @ PM.T
    H = np.where(np.abs(H) < 0.2, 0.2, H)
    r = E2 / H - 1
    rr = lambda m: np.sqrt((np.abs(r[:, m]) ** 2).mean(1))
    amp = np.abs(y)
    t = n - n.mean()
    slope = (amp * t).sum(1) / (t ** 2).sum()
    kurt = (amp ** 4).mean(1) / ((amp ** 2).mean(1) ** 2)
    papr = 10 * np.log10((amp ** 2).max(1) / (amp ** 2).mean(1))
    cf = np.stack([cfo / 1e3, dc, fl_in, fl_oob, slope, kurt, papr, rr(np.ones(12, bool)), rr(G1), rr(G2), rr(G3)], 1)
    return np.nan_to_num(cf, nan=0.0, posinf=0.0, neginf=0.0), valid


def hw_raw(c: np.ndarray, raw_power: np.ndarray | None = None) -> np.ndarray:
    """All 94 hardware measurements of complex packets c (n, L)."""
    h = np.nan_to_num(hand_features(c, raw_power))
    cf, valid = stf_features(c)
    return np.concatenate([h, cf, valid[:, None].astype(np.float64)], 1).astype(np.float32)


def hw_raw_from_xy(x: np.ndarray) -> np.ndarray:
    """From stored (n, L, 2) float packets: keeps the received power as a feature (log_power), then normalises."""
    c = x[..., 0].astype(np.float64) + 1j * x[..., 1].astype(np.float64)
    pw = (np.abs(c) ** 2).mean(1)
    return hw_raw(c / np.sqrt(pw[:, None] + EPS), raw_power=pw)


def compute_hw_for_dataset(ds, chunk: int = 20000) -> np.ndarray:
    out = np.empty((ds.N, N_HW), np.float32)
    for s in range(0, ds.N, chunk):
        out[s:s + chunk] = hw_raw_from_xy(np.asarray(ds.X[s:s + chunk]))
    return out


class HWNormalizer:
    """Per-receiver centering with unlabeled reference packets, global scaling, clipping (as Hawraa nb 08 to 20)."""

    def fit(self, F: np.ndarray, rx: np.ndarray, n_rx: int):
        F = np.nan_to_num(np.asarray(F, np.float64))
        valid = F[:, -1] > 0.5
        self.mu = np.zeros((n_rx, F.shape[1]))
        for r in range(n_rx):
            m = rx == r
            if m.any():
                self.mu[r, :N_HAND] = F[m, :N_HAND].mean(0)
                mv = m & valid
                if mv.any():
                    self.mu[r, N_HAND:N_HAND + N_STF] = F[mv, N_HAND:N_HAND + N_STF].mean(0)
        C = self._center(F, rx)
        self.sd = C.std(0) + 1e-6
        self.sd[-1] = 1.0
        return self

    def _center(self, F, rx):
        C = F - self.mu[rx]
        valid = F[:, -1:] > 0.5
        C[:, N_HAND:N_HAND + N_STF] *= valid
        C[:, -1] = F[:, -1]
        return C

    def transform(self, F: np.ndarray, rx: np.ndarray) -> np.ndarray:
        C = self._center(np.nan_to_num(np.asarray(F, np.float64)), np.asarray(rx))
        return np.clip(C / self.sd, -5, 5).astype(np.float32)

    def refit_means(self, F: np.ndarray, rx: np.ndarray, n_rx: int):
        """New receivers (the locked test): re-estimate the per-receiver means from their unlabeled reference traffic,
        keep the training scale. Returns a new normaliser."""
        o = HWNormalizer().fit(F, rx, n_rx)
        o.sd = self.sd.copy()
        return o

    def state(self):
        return {"mu": self.mu, "sd": self.sd}

    @classmethod
    def from_state(cls, s):
        o = cls()
        o.mu, o.sd = np.asarray(s["mu"]), np.asarray(s["sd"])
        return o


# ---------------------------------------------------------------------- non-ML quantities (Zahraa nb 47)
def cfo_khz(c: np.ndarray, stf_end: int = 200) -> np.ndarray:
    """Carrier frequency offset from the repetition of the short training field (kHz)."""
    z = (c[:, LAG:stf_end] * np.conj(c[:, :stf_end - LAG])).sum(1)
    return np.angle(z) * FS / (2 * np.pi * LAG) / 1e3


def log_spectrum(c: np.ndarray) -> np.ndarray:
    X = np.fft.fftshift(np.fft.fft(c, axis=1), axes=1)
    return 10 * np.log10(np.abs(X) ** 2 + 1e-6)


def derotated_spectrum(c: np.ndarray) -> np.ndarray:
    """Log spectrum after removing each packet's own CFO (the 'shape' of the fingerprint)."""
    n = np.arange(c.shape[1])
    f = cfo_khz(c) * 1e3
    return log_spectrum(c * np.exp(-2j * np.pi * f[:, None] * n[None, :] / FS))
