"""Embeddings + raw features for the Meta-style 'where & when' figure.

For every run: windows ending at tau = onset + delta (delta in -2..+4 s, 0.25 s steps) for every
clean intent onset, plus rest windows (tte > 3 s, >1 s after speech) as negatives.
Saves per run (cache/tc/<run>.npz):
  ubm   (N, 128, 768) fp16  last-patch token per channel (universal-brain-base, 128-ch context)
  raw   (N, 128, 7)         log band powers + slow potential of the same 0.5 s window
  delta (N,) offset (nan for rest), y (N,) 1 = onset-locked, 0 = rest, onset_id (N,)
Usage: stageB_timecourse.py [subjects...]
"""
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import embed as E  # noqa: E402
from features import preprocess, window_features  # noqa: E402
from io_ds007591 import list_runs, load_run  # noqa: E402
from samples import build, onsets_cached  # noqa: E402

OUT = os.path.join(HERE, "..", "cache", "tc")
DELTAS = np.round(np.arange(-2.0, 4.0001, 0.25), 2)
N_REST = 600


def covert_lag(sub: str) -> float:
    d = pd.concat([pd.read_csv(os.path.join(HERE, "..", "cache", "onsets", f), sep="\t")
                   for f in os.listdir(os.path.join(HERE, "..", "cache", "onsets"))
                   if f.startswith(f"sub-{sub}_") and "task-overt" in f])
    d = d[(d.rep == 0) & (d.score >= 2.5)]
    return float(d.start.median())


def main():
    subs = sys.argv[1:] or [str(i) for i in range(1, 10)]
    os.makedirs(OUT, exist_ok=True)
    paths = [p for p in list_runs() if os.path.basename(p).split("_")[0][4:] in subs]
    rng = np.random.default_rng(0)
    for p in paths:
        name = os.path.basename(p)[:-8]
        fn = os.path.join(OUT, name + ".npz")
        if os.path.exists(fn):
            continue
        t0 = time.time()
        r = load_run(p)
        dur = r.raw.times[-1]
        if r.condition == "covert":
            lag = covert_lag(r.subject)
            on = r.events.onset.to_numpy() + lag
        else:
            tr = onsets_cached(r)
            f = tr[(tr.rep == 0) & (tr.score >= 2.5)]
            on = f.t.to_numpy()
        df = build(r, covert_lag=covert_lag(r.subject) if r.condition == "covert" else None)
        rest = df[(df.t0_label == 0) & (df.tte > 3.0)].tau.to_numpy()
        rest = rng.choice(rest, min(N_REST, len(rest)), replace=False) if len(rest) else rest
        taus, delta, y, oid = [], [], [], []
        for i, o in enumerate(on):
            for d in DELTAS:
                t = o + d
                if E.CTX + 0.1 < t < dur - 0.1:
                    taus.append(t); delta.append(d); y.append(1); oid.append(i)
        for t in rest:
            taus.append(t); delta.append(np.nan); y.append(0); oid.append(-1)
        taus = np.asarray(taus)
        raw_mne = E.to_raw(r)
        x, pos = E.processed(raw_mne)
        ubm = E.encode(x, pos, taus)["last"]
        rawf = window_features(preprocess(r), r.raw.info["sfreq"], taus)
        np.savez(fn, ubm=ubm, raw=rawf, tau=taus, delta=np.asarray(delta), y=np.asarray(y),
                 onset_id=np.asarray(oid), ch=np.array(r.raw.ch_names), subject=r.subject,
                 cond=r.condition, acq=r.acq)
        print(f"{name[:62]:62s} onsets={len(on):3d} N={len(taus):5d} {time.time()-t0:5.0f}s", flush=True)


if __name__ == "__main__":
    main()
