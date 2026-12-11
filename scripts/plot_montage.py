"""Where are the 128 g.tec UHD electrodes? Render on fsaverage scalp + cortex (MNE head frame ->
MNI via fsaverage-trans, the same mapping universal-brain uses). Also 2D sensor layout with names."""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from io_ds007591 import list_runs, load_run  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "figs")
sub = sys.argv[1] if len(sys.argv) > 1 else "1"
path = [p for p in list_runs() if f"/sub-{sub}/" in p][0]
r = load_run(path)
pos = np.array([r.raw.info["chs"][i]["loc"][:3] for i in range(len(r.raw.ch_names))])
print("pos range (m):", pos.min(0).round(3), pos.max(0).round(3))
print("centroid (m):", pos.mean(0).round(3))

fig = mne.viz.plot_sensors(r.raw.info, kind="topomap", show_names=True, show=False)
fig.set_size_inches(11, 11)
fig.savefig(os.path.join(OUT, f"montage2d_sub{sub}.png"), dpi=90)

from brainviz import register_patch, render  # noqa: E402

pos = register_patch(pos)
np.save(os.path.join(os.path.dirname(__file__), "..", "cache", "uhd_pos_registered_head.npy"), pos)

shots = render(pos, views=("left", "front", "top"), title=f"sub-{sub} UHD 128ch")
fig, ax = plt.subplots(1, 3, figsize=(18, 5.5))
for a, s_ in zip(ax, shots):
    a.imshow(s_); a.axis("off")
fig.tight_layout()
fn = os.path.join(OUT, f"montage3d_sub{sub}.png")
fig.savefig(fn, dpi=90)
print("saved", fn)
