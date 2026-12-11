"""Loading + event extraction for OpenNeuro ds007591 (g.tec 128-ch, 256 Hz, 5 colour words).

Trial layout (from events.tsv): onset = start of a 6.25 s window holding 5 paced repetitions
(1.25 s each) of one word; trials are ~10 s apart, so the gaps are rest.
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass

import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "ds007591")
WORDS = ["green", "magenta", "orange", "violet", "yellow"]
REP = 1.25  # s per paced repetition
NREP = 5


@dataclass
class Run:
    path: str
    subject: str
    condition: str  # overt | minimallyovert | covert
    acq: str  # calibration | online
    raw: mne.io.BaseRaw  # EEG only, positions set
    aux: dict[str, np.ndarray]  # bipolar MIC / EOG / EMG_U / EMG_L at raw sfreq
    events: pd.DataFrame
    bads: list[str]


def list_runs(root: str = ROOT) -> list[str]:
    return sorted(glob.glob(os.path.join(root, "sub-*", "ses-*", "eeg", "*_eeg.edf"))
                  + glob.glob(os.path.join(root, "sub-*", "ses-*", "eeg", "*_eeg.set")))


def _meta(path: str) -> tuple[str, str, str]:
    b = os.path.basename(path)
    sub = re.search(r"sub-(\w+?)_", b).group(1)
    cond = re.search(r"task-(\w+?)_", b).group(1)
    acq = re.search(r"acq-(\w+?)_", b).group(1)
    return sub, cond, acq


def _bipolar(raw: mne.io.BaseRaw, base: str) -> np.ndarray:
    names = raw.ch_names
    p, m = f"{base}+", f"{base}-"
    return raw.get_data(picks=[names.index(p)])[0] - raw.get_data(picks=[names.index(m)])[0]


def load_run(path: str) -> Run:
    sub, cond, acq = _meta(path)
    stem = path[: -len("_eeg.edf")]
    if path.endswith(".set"):
        raw = mne.io.read_raw_eeglab(path, preload=True, verbose="error")
    else:
        raw = mne.io.read_raw_edf(path, preload=True, verbose="error")
    aux = {
        "MIC": _bipolar(raw, "MIC"),
        "EOG": _bipolar(raw, "EOG"),
        "EMG_U": _bipolar(raw, "EMG_UPPER_OOris"),
        "EMG_L": _bipolar(raw, "EMG_LOWER_OOris"),
    }
    eeg = [c for c in raw.ch_names if c.startswith("EEG")]
    raw.pick(eeg)
    raw.set_channel_types({c: "eeg" for c in eeg}, verbose="error")
    # electrodes.tsv lives at session level; coordinates in subject head space, mm
    etsv = glob.glob(os.path.join(os.path.dirname(path), "*_electrodes.tsv"))
    if etsv:
        el = pd.read_csv(etsv[0], sep="\t").set_index("name")
        pos = {c: el.loc[c, ["x", "y", "z"]].to_numpy(float) / 1000.0 for c in eeg if c in el.index}
        raw.set_montage(mne.channels.make_dig_montage(pos, coord_frame="head"), on_missing="ignore")
    ev = pd.read_csv(stem + "_events.tsv", sep="\t")
    bads: list[str] = []
    bj = stem + "_bad_channels.json"
    if os.path.exists(bj):
        import json

        d = json.load(open(bj))
        bads = d.get("bad_channels", d if isinstance(d, list) else [])
    return Run(path, sub, cond, acq, raw, aux, ev, list(bads))


def envelope(x: np.ndarray, sfreq: float, band=(20.0, 120.0), smooth_hz=10.0) -> np.ndarray:
    hi = min(band[1], sfreq / 2 - 1)
    sos = butter(4, [band[0], hi], btype="band", fs=sfreq, output="sos")
    e = np.abs(sosfiltfilt(sos, x))
    sos2 = butter(2, smooth_hz, btype="low", fs=sfreq, output="sos")
    return sosfiltfilt(sos2, e)


def acoustic_onsets(run: Run, k_mad: float = 6.0, min_gap: float = 0.6) -> np.ndarray:
    """Speech onsets (s) from the MIC envelope: first crossing of median + k*MAD
    measured over rest periods, debounced by min_gap. Only meaningful for overt runs."""
    sf = run.raw.info["sfreq"]
    env = envelope(run.aux["MIC"], sf)
    t = np.arange(env.size) / sf
    rest = np.ones(env.size, bool)
    for o, d in zip(run.events.onset, run.events.duration):
        rest[(t >= o - 0.5) & (t <= o + d + 1.0)] = False
    med = np.median(env[rest])
    mad = np.median(np.abs(env[rest] - med)) + 1e-12
    above = env > med + k_mad * mad
    rising = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    out, last = [], -1e9
    for i in rising:
        if t[i] - last >= min_gap:
            out.append(t[i])
            last = t[i]
    return np.asarray(out)


def emg_onsets(run: Run, k_mad: float = 4.0, min_gap: float = 0.7, quiet_before: float = 2.0,
               min_dur: float = 0.08) -> pd.DataFrame:
    """Articulation onsets from lip EMG (upper+lower orbicularis oris), the ground truth for
    overt / minimally-overt runs (the MIC channel is noise, and events.tsv windows are offset).

    Returns rows: t (s), first (True if >= quiet_before s of EMG silence precedes it: a clean
    rest->speech intent onset), word/label of the trial window that contains or precedes it."""
    sf = run.raw.info["sfreq"]
    env = envelope(run.aux["EMG_L"], sf) + envelope(run.aux["EMG_U"], sf)
    med = np.median(env)
    z = (env - med) / (np.median(np.abs(env - med)) + 1e-12)
    above = z > k_mad
    rise = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    fall = np.flatnonzero(~above[1:] & above[:-1]) + 1
    t = np.arange(env.size) / sf
    rows, last_end = [], -1e9
    for i in rise:
        j = fall[fall > i]
        j = j[0] if j.size else env.size - 1
        if (j - i) / sf < min_dur:
            continue  # spike, not an articulation burst
        if t[i] - last_end < min_gap and rows:
            last_end = t[j]
            continue  # same burst / syllable
        # label: the trial whose window starts before this onset (most recent cue)
        k = np.searchsorted(run.events.onset.to_numpy(), t[i]) - 1
        word, lab = (run.events.trial_type.iloc[k], int(run.events.value.iloc[k])) if k >= 0 else (None, -1)
        rows.append(dict(t=t[i], first=(t[i] - last_end) >= quiet_before, word=word, label=lab))
        last_end = t[j]
    return pd.DataFrame(rows)


def emg_z(run: Run) -> np.ndarray:
    sf = run.raw.info["sfreq"]
    env = envelope(run.aux["EMG_L"], sf) + envelope(run.aux["EMG_U"], sf)
    med = np.median(env)
    return (env - med) / (np.median(np.abs(env - med)) + 1e-12)


def train_onsets(run: Run, search=(-1.0, 9.0), periods=np.arange(1.10, 1.46, 0.02), burst=0.35,
                 k_on: float = 3.0) -> pd.DataFrame:
    """Per trial, fit a 5-pulse comb (start s, period P) to the lip-EMG z-envelope after the cue.
    Score = mean z inside the 5 bursts minus mean z in the gaps. Each rep onset is then refined to
    the first sample within [-0.3, +0.3] s of its comb tooth where z crosses k_on.

    Returns one row per repetition: trial, rep (0 = intent onset after rest), t, period, score, word, label."""
    sf = run.raw.info["sfreq"]
    z = emg_z(run)
    zc = np.concatenate([[0.0], np.cumsum(np.clip(z, -5, 30))])

    def mean_z(a, b):
        a, b = int(a * sf), int(b * sf)
        a, b = min(max(a, 0), z.size), min(max(b, 0), z.size)
        return (zc[b] - zc[a]) / max(b - a, 1)

    rows = []
    for ti, (cue, word, lab) in enumerate(zip(run.events.onset, run.events.trial_type, run.events.value)):
        best = (-1e9, None, None)
        for P in periods:
            for s in np.arange(search[0], search[1], 0.02):
                t0 = cue + s
                on = np.mean([mean_z(t0 + k * P, t0 + k * P + burst) for k in range(NREP)])
                off = np.mean([mean_z(t0 + k * P + burst + 0.1, t0 + (k + 1) * P - 0.1) for k in range(NREP - 1)]
                              + [mean_z(t0 - 1.0, t0 - 0.1)])
                if on - off > best[0]:
                    best = (on - off, s, P)
        score, s, P = best
        for k in range(NREP):
            tooth = cue + s + k * P
            a, b = int((tooth - 0.3) * sf), int((tooth + 0.3) * sf)
            seg = z[max(a, 0):b]
            hit = np.flatnonzero(seg > k_on)
            t = (max(a, 0) + hit[0]) / sf if hit.size else tooth
            rows.append(dict(trial=ti, rep=k, t=t, cue=cue, start=s, period=P, score=score,
                             word=word, label=-1 if pd.isna(lab) else int(lab)))
    return pd.DataFrame(rows)


def paced_onsets(run: Run) -> pd.DataFrame:
    """Nominal repetition onsets from the trial windows (5 per trial).
    rep==0 is the first word after rest: the clean intent onset."""
    rows = []
    for _, r in run.events.iterrows():
        for k in range(NREP):
            rows.append(dict(t=r.onset + k * REP, rep=k, word=r.trial_type, label=int(r.value)))
    return pd.DataFrame(rows)
