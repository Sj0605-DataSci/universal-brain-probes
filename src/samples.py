"""Decision-time samples for every task, from comb-fitted EMG onsets.

A sample = a decision time tau; the model sees EEG ending at tau (last 0.5 s token = the
-500..0 ms pre-speech window when tau is a speech onset).

Columns:
  tau, tte (time to next clean intent onset), since_cue, since_speech_end,
  t0_label  : 1 = window ends at an intent onset (tau == onset), 0 = rest (tte > 2 s, quiet > 1 s), -1 = unused
  hz_bin    : time-to-onset bin for the hazard task: 0:(0,.5] 1:(.5,1] 2:(1,1.5] 3:(1.5,2] 4:>2 ; -1 = excluded
  cond      : overt | minimallyovert | covert
  word/label: the upcoming word (for T3)
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from io_ds007591 import Run, train_onsets

CACHE = os.path.join(os.path.dirname(__file__), "..", "cache", "onsets")
HZ_EDGES = np.array([0.0, 0.5, 1.0, 1.5, 2.0])


def onsets_cached(run: Run) -> pd.DataFrame:
    os.makedirs(CACHE, exist_ok=True)
    fn = os.path.join(CACHE, os.path.basename(run.path).replace("_eeg.edf", "_onsets.tsv").replace("_eeg.set", "_onsets.tsv"))
    if os.path.exists(fn):
        return pd.read_csv(fn, sep="\t")
    tr = train_onsets(run)
    tr.to_csv(fn, sep="\t", index=False)
    return tr


def build(run: Run, step: float = 0.25, ctx: float = 8.0, min_score: float = 2.5,
          covert_lag: float | None = None) -> pd.DataFrame:
    """covert runs have no EMG ground truth: intent onsets are placed at cue + covert_lag
    (the subject's median overt start lag) and flagged `onset_src='cue+lag'`."""
    sf = run.raw.info["sfreq"]
    dur = run.raw.times[-1]
    cues = run.events.onset.to_numpy()
    if run.condition == "covert":
        if covert_lag is None:
            return pd.DataFrame()
        tr = pd.DataFrame(dict(trial=np.arange(len(cues)), rep=0, t=cues + covert_lag, cue=cues,
                               period=1.25, score=np.inf, word=run.events.trial_type.to_numpy(),
                               label=run.events.value.fillna(-1).to_numpy().astype(int)))
        src = "cue+lag"
    else:
        tr = onsets_cached(run)
        src = "emg"
    first = tr[tr.rep == 0].copy()
    good = first[first.score >= min_score]
    bad = first[first.score < min_score]
    on = good.t.to_numpy()
    # speaking intervals: [rep0, rep0 + 5*period + 0.5]; uncertain: whole windows of low-score trials
    speak = [(t, t + 5 * p + 0.5) for t, p in zip(good.t, good.period)]
    unsure = [(c - 0.5, c + 11.0) for c in bad.cue]

    taus = np.arange(ctx, dur - 0.5, step)
    taus = np.unique(np.concatenate([taus, on[on > ctx]]))  # exact onsets included
    rows = []
    for tau in taus:
        if any(a < tau <= b for a, b in speak) or any(a <= tau <= b for a, b in unsure):
            continue
        k = np.searchsorted(on, tau - 1e-9)  # next onset at/after tau
        tte = on[k] - tau if k < len(on) else np.inf
        prev_end = max([b for a, b in speak if b <= tau], default=-np.inf)
        kc = np.searchsorted(cues, tau) - 1
        since_cue = tau - cues[kc] if kc >= 0 else np.inf
        exact = np.isclose(tte, 0.0, atol=1e-6)
        if exact:
            t0 = 1
        elif tte > 2.0 and tau - prev_end > 1.0:
            t0 = 0
        else:
            t0 = -1
        if exact or tte > 0:
            hz = int(np.searchsorted(HZ_EDGES, tte, side="left")) - 1 if not exact else 0
            hz = min(max(hz, 0), 4)
        else:
            hz = -1
        nxt = good.iloc[k] if k < len(on) else None
        rows.append(dict(tau=tau, tte=tte, since_cue=since_cue, since_speech_end=tau - prev_end,
                         t0_label=t0, hz_bin=hz, exact_onset=bool(exact),
                         word=None if nxt is None else nxt.word, label=-1 if nxt is None else int(nxt.label)))
    df = pd.DataFrame(rows)
    df["subject"], df["cond"], df["acq"], df["run"] = run.subject, run.condition, run.acq, os.path.basename(run.path)
    df["onset_src"] = src
    return df
