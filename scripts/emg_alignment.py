"""Where does articulation actually happen relative to the labelled trial windows?
Trial-averaged lip-EMG envelope (z-scored per run) in [-6, +12] s around each events.tsv onset,
per run, plus the per-trial heatmap for one run. Covert runs act as the no-movement reference."""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from io_ds007591 import envelope, list_runs, load_run  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "figs")
subs = sys.argv[1:] or ["1"]
PRE, POST = 6.0, 12.0

runs = [p for p in list_runs() if any(f"/sub-{s}/" in p for s in subs) and "calibration" in p]
fig, axes = plt.subplots(len(runs), 2, figsize=(16, 2.6 * len(runs)), squeeze=False,
                         gridspec_kw=dict(width_ratios=[1, 1.4]))
for row, path in enumerate(runs):
    r = load_run(path)
    sf = r.raw.info["sfreq"]
    env = envelope(r.aux["EMG_L"], sf) + envelope(r.aux["EMG_U"], sf)
    env = (env - np.median(env)) / (np.median(np.abs(env - np.median(env))) + 1e-12)
    n0, n1 = int(PRE * sf), int(POST * sf)
    ep = np.stack([env[int(o * sf) - n0:int(o * sf) + n1] for o in r.events.onset
                   if int(o * sf) - n0 >= 0 and int(o * sf) + n1 <= env.size])
    lag = np.arange(-n0, n1) / sf
    m = np.median(ep, 0)
    ax = axes[row, 0]
    ax.plot(lag, m, c="C3")
    ax.axvspan(0, 6.25, color="g", alpha=0.12)
    for k in range(5):
        ax.axvline(k * 1.25, c="g", lw=0.5, ls="--")
    pk = lag[np.argmax(m)]
    ax.set_title(f"{r.subject} {r.condition}: median lip-EMG (MAD z); peak at {pk:+.2f}s", fontsize=9)
    ax = axes[row, 1]
    ax.imshow(np.clip(ep, 0, 15), aspect="auto", extent=[lag[0], lag[-1], len(ep), 0], cmap="magma")
    ax.axvline(0, c="c", lw=0.8); ax.axvline(6.25, c="c", lw=0.8)
    ax.set_ylabel("trial")
    # where does EMG energy sit: inside labelled window vs before vs after
    inside = ep[:, (lag >= 0) & (lag < 6.25)].mean()
    before = ep[:, (lag >= -6) & (lag < 0)].mean()
    after = ep[:, (lag >= 6.25) & (lag < 12)].mean()
    print(f"{os.path.basename(path)[:60]:60s} before {before:6.2f}  inside {inside:6.2f}  after {after:6.2f}  peak {pk:+.2f}s")
axes[-1, 0].set_xlabel("s from events.tsv onset"); axes[-1, 1].set_xlabel("s from events.tsv onset")
fig.tight_layout()
fn = os.path.join(OUT, f"emg_alignment_sub{'-'.join(subs)}.png")
fig.savefig(fn, dpi=100)
print("saved", fn)
