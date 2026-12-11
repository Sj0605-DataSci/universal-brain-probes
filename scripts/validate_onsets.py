"""Sanity-check EMG-derived onsets per run: counts, spacing, first-onset lag after the cue."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from io_ds007591 import emg_onsets, list_runs, load_run  # noqa: E402

subs = sys.argv[1:] or ["1"]
print(f"{'run':58s} {'trials':>6s} {'onsets':>6s} {'first':>5s} {'gap_med':>7s} {'1st_lag_med':>11s} {'1st_lag_iqr':>13s}")
for path in list_runs():
    if not any(f"/sub-{s}/" in path for s in subs) or "covert" in path.replace("overt_", "X").split("task-")[1][:6]:
        pass
    r = load_run(path)
    on = emg_onsets(r)
    if on.empty:
        print(os.path.basename(path)[:58], "no onsets"); continue
    gaps = np.diff(on.t.to_numpy())
    cue = r.events.onset.to_numpy()
    f = on[on["first"]].t.to_numpy()
    k = np.searchsorted(cue, f) - 1
    lag = f[k >= 0] - cue[k[k >= 0]]
    print(f"{os.path.basename(path)[:58]:58s} {len(r.events):6d} {len(on):6d} {len(f):5d} {np.median(gaps[gaps<3]):7.2f} "
          f"{np.median(lag):11.2f} {np.percentile(lag,25):6.2f}..{np.percentile(lag,75):5.2f}")
