"""First look: MIC envelope vs paced repetition times vs lip EMG for one run.
Answers: are acoustic onsets detectable at 256 Hz, and how far are they from the paced grid?"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from io_ds007591 import acoustic_onsets, envelope, list_runs, load_run, paced_onsets  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "figs")
os.makedirs(OUT, exist_ok=True)

runs = [p for p in list_runs() if "task-overt" in p and "calibration" in p]
if len(sys.argv) > 1:
    runs = [p for p in list_runs() if sys.argv[1] in p]
path = runs[0]
r = load_run(path)
sf = r.raw.info["sfreq"]
print(os.path.basename(path), "sfreq", sf, "dur", r.raw.times[-1], "trials", len(r.events), "bads", len(r.bads))

ac = acoustic_onsets(r)
pc = paced_onsets(r)
# match each paced onset to the nearest acoustic onset within +-0.6 s
lags = []
for t in pc.t:
    if ac.size:
        j = np.argmin(np.abs(ac - t))
        if abs(ac[j] - t) < 0.6:
            lags.append(ac[j] - t)
lags = np.array(lags)
print(f"acoustic onsets: {ac.size}  paced: {len(pc)}  matched: {lags.size}")
if lags.size:
    print(f"acoustic - paced lag: median {np.median(lags)*1e3:.0f} ms, IQR {np.percentile(lags,25)*1e3:.0f}..{np.percentile(lags,75)*1e3:.0f} ms")

t = np.arange(r.aux["MIC"].size) / sf
t0 = r.events.onset.iloc[2] - 3
sel = (t > t0) & (t < t0 + 20)
fig, ax = plt.subplots(4, 1, figsize=(14, 8), sharex=True)
ax[0].plot(t[sel], r.aux["MIC"][sel], lw=0.5); ax[0].set_ylabel("MIC")
ax[1].plot(t[sel], envelope(r.aux["MIC"], sf)[sel], lw=0.8); ax[1].set_ylabel("MIC env")
ax[2].plot(t[sel], envelope(r.aux["EMG_L"], sf, band=(20, 120))[sel], lw=0.8, c="C3"); ax[2].set_ylabel("lip EMG env")
eeg = r.raw.get_data(picks=[0])[0]
ax[3].plot(t[sel], eeg[sel] * 1e6, lw=0.5, c="k"); ax[3].set_ylabel("EEG001 uV")
for a in ax:
    for x in pc.t[(pc.t > t0) & (pc.t < t0 + 20)]:
        a.axvline(x, c="g", ls="--", lw=0.7)
    for x in ac[(ac > t0) & (ac < t0 + 20)]:
        a.axvline(x, c="r", lw=0.7)
ax[0].set_title(f"{os.path.basename(path)} | green: paced grid, red: detected acoustic onset")
fig.tight_layout()
fn = os.path.join(OUT, "inspect_" + os.path.basename(path).replace("_eeg.edf", ".png"))
fig.savefig(fn, dpi=110)
print("saved", fn)
