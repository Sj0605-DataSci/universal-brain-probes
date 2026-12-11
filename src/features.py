"""Classical window features + preprocessing variants shared by baselines and controls."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

from io_ds007591 import Run

BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 70), (70, 120)]
FEAT_NAMES = ["delta", "theta", "alpha", "beta", "gamma", "hgamma", "slow"]


def preprocess(run: Run, clean_emg: bool = False) -> np.ndarray:
    """(C, T) EEG: average reference, 0.5-120 Hz band-pass, 50/100 Hz notch.
    clean_emg: regress bipolar lip-EMG (x2) + EOG (high-passed, plus their rectified envelopes)
    out of every EEG channel by least squares over the whole run."""
    sf = run.raw.info["sfreq"]
    x = run.raw.get_data()
    x = x - x.mean(0, keepdims=True)
    sos = butter(4, [0.5, min(120, sf / 2 - 2)], btype="band", fs=sf, output="sos")
    x = sosfiltfilt(sos, x, axis=1)
    for f0 in (50, 100):
        if f0 < sf / 2 - 1:
            sosn = butter(2, [f0 - 1.5, f0 + 1.5], btype="bandstop", fs=sf, output="sos")
            x = sosfiltfilt(sosn, x, axis=1)
    if clean_emg:
        regs = []
        for k in ("EMG_U", "EMG_L", "EOG"):
            a = sosfiltfilt(sos, run.aux[k])
            regs += [a, np.abs(a)]
        R = np.stack(regs + [np.ones_like(regs[0])], 1)  # (T, 7)
        beta, *_ = np.linalg.lstsq(R, x.T, rcond=None)
        x = x - (R @ beta).T
    return x.astype(np.float32)


def window_features(x: np.ndarray, sf: float, taus: np.ndarray, win: float = 0.5,
                    base: tuple[float, float] = (-1.5, -1.0)) -> np.ndarray:
    """x: (C, T). For each decision time tau -> (N, C, 7): log band power in [tau-win, tau]
    and slow potential = mean(0.1-4 Hz signal in window) - mean(baseline window)."""
    n = int(win * sf)
    sos = butter(2, 4.0, btype="low", fs=sf, output="sos")
    xs = sosfiltfilt(sos, x, axis=1)
    out = np.zeros((len(taus), x.shape[0], len(FEAT_NAMES)), np.float32)
    for i, tau in enumerate(taus):
        b = int(round(tau * sf))
        seg = x[:, b - n:b]
        f, p = welch(seg, fs=sf, nperseg=min(n, 64), noverlap=32, nfft=int(sf), axis=1)
        for j, (lo, hi) in enumerate(BANDS):
            m = (f >= lo) & (f < hi)
            out[i, :, j] = np.log(p[:, m].mean(1) + 1e-30)
        b0, b1 = int(round((tau + base[0]) * sf)), int(round((tau + base[1]) * sf))
        out[i, :, 6] = (xs[:, b - n:b].mean(1) - xs[:, b0:b1].mean(1)) * 1e6
    return out


def aux_features(run: Run, taus: np.ndarray, win: float = 0.5) -> np.ndarray:
    """EMG/EOG control features: log power of lip EMG (x2, 20-120 Hz) and EOG (0.5-15 Hz)."""
    sf = run.raw.info["sfreq"]
    n = int(win * sf)
    s_emg = butter(4, [20, min(120, sf / 2 - 2)], btype="band", fs=sf, output="sos")
    s_eog = butter(2, [0.5, 15], btype="band", fs=sf, output="sos")
    sig = [sosfiltfilt(s_emg, run.aux["EMG_U"]), sosfiltfilt(s_emg, run.aux["EMG_L"]), sosfiltfilt(s_eog, run.aux["EOG"])]
    out = np.zeros((len(taus), 3), np.float32)
    for i, tau in enumerate(taus):
        b = int(round(tau * sf))
        for k, s in enumerate(sig):
            out[i, k] = np.log(np.mean(s[b - n:b] ** 2) + 1e-30)
    return out
