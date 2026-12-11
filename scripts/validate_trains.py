"""Comb-fit validation: per run, distribution of train start (s after cue), period and fit score,
plus the per-trial lip-EMG heatmap re-aligned to the fitted intent onset (rep 0)."""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from io_ds007591 import emg_z, list_runs, load_run  # noqa: E402
from samples import onsets_cached  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "figs")
CACHE = os.path.join(os.path.dirname(__file__), "..", "cache", "onsets")
os.makedirs(CACHE, exist_ok=True)
subs = sys.argv[1:] or ["1"]
runs = [p for p in list_runs() if any(f"/sub-{s}/" in p for s in subs) and "calibration" in p]
fig, axes = plt.subplots(len(runs), 2, figsize=(14, 2.8 * len(runs)), squeeze=False)
for row, path in enumerate(runs):
    r = load_run(path)
    sf = r.raw.info["sfreq"]
    tr = onsets_cached(r)
    first = tr[tr.rep == 0]
    print(f"{os.path.basename(path)[:58]:58s} start {first.start.median():5.2f}s "
          f"[{first.start.quantile(.1):4.2f},{first.start.quantile(.9):4.2f}]  period {first.period.median():.2f}  "
          f"score med {first.score.median():5.2f}  q10 {first.score.quantile(.1):5.2f}")
    z = emg_z(r)
    pre, post = 3.0, 8.0
    ep = np.stack([z[int((t - pre) * sf):int((t + post) * sf)] for t in first.t
                   if (t - pre) > 0 and (t + post) * sf < z.size])
    order = np.argsort(first.score.to_numpy()[: len(ep)])[::-1]
    ax = axes[row, 0]
    ax.imshow(np.clip(ep[order], 0, 15), aspect="auto", extent=[-pre, post, len(ep), 0], cmap="magma")
    ax.axvline(0, c="c", lw=0.8)
    ax.set_title(f"{r.subject} {r.condition}: EMG aligned to fitted intent onset (sorted by fit score)", fontsize=9)
    ax = axes[row, 1]
    ax.hist(first.score, bins=30, color="C0")
    ax.set_title(f"fit score  | start after cue median {first.start.median():.2f}s", fontsize=9)
fig.tight_layout()
fn = os.path.join(OUT, f"trains_sub{'-'.join(subs)}.png")
fig.savefig(fn, dpi=100)
print("saved", fn)
