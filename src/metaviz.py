"""Meta-FAIR-style 'where & when' panels (after the Universal Brain Model blog, section 05):
dark background, grey cortex inside a tinted translucent head shell, electrodes as spheres whose
colour and size encode decoding r (grey if r <= 0); below, r over time around onset for the model
(coloured, CI band) vs the raw recording (grey), dashed onset, shaded task window."""
from __future__ import annotations

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

from brainviz import _fs, _mesh, head_to_mri

pv.OFF_SCREEN = True
BG = "#0b0d12"
PALETTE = {"overt": "#5fd3b5", "minimallyovert": "#5b9cf5", "covert": "#a98bf0"}
LABEL = {"overt": "Overt", "minimallyovert": "Minimally overt", "covert": "Covert"}
GREY = "#8a8f98"


def _cmap(color):
    return mcolors.LinearSegmentedColormap.from_list("c", [mcolors.to_rgb(color) + (1,), (0.95, 0.97, 1.0, 1.0)])


def brain_image(pos_head: np.ndarray, r: np.ndarray, color: str, size=(900, 700), view="left",
                rmax: float | None = None) -> np.ndarray:
    fs = _fs()
    pos = head_to_mri(pos_head)
    p = pv.Plotter(off_screen=True, window_size=size)
    p.set_background(BG)
    p.enable_anti_aliasing("ssaa")
    for hemi in ("lh", "rh"):
        p.add_mesh(_mesh(*fs["pial"][hemi]), color="#5b5c60", smooth_shading=True, specular=0.15,
                   ambient=0.25, diffuse=0.7)
    head = _mesh(*fs["head"]).smooth(n_iter=50)
    # keep the cranial cap only (Meta shows the shell around the brain, not the face/neck)
    head = head.clip(normal=(0, 0, -1), origin=(0, 0, -0.035), invert=True)
    p.add_mesh(head, color=color, opacity=0.10, smooth_shading=True, ambient=0.6, diffuse=0.3)
    rmax = rmax or max(np.nanmax(r), 1e-6)
    cm = _cmap(color)
    for xyz, v in zip(pos, r):
        out = (xyz - np.array([0, -0.01, 0.0])) * 1.04  # sit slightly above scalp
        if not np.isfinite(v) or v <= 0:
            c, rad = "#3a3d44", 0.0019
        else:
            f = min(v / rmax, 1.0)
            c, rad = cm(f)[:3], 0.0021 + 0.0030 * f
        p.add_mesh(pv.Sphere(radius=rad, center=out, theta_resolution=16, phi_resolution=16), color=c,
                   ambient=0.5, diffuse=0.6, specular=0.3, smooth_shading=True)
    cam = {"left": [(-0.36, -0.02, 0.05), (0, -0.015, 0.015), (0, 0, 1)],
           "left_front": [(-0.36, 0.30, 0.08), (0, -0.01, 0.015), (0, 0, 1)]}[view]
    p.camera_position = cam
    img = p.screenshot(return_img=True)
    p.close()
    return img


def style_curve(ax, t, ubm_mean, ubm_lo, ubm_hi, raw_mean, color, task_window=(-0.5, 0.0),
                ref: float | None = None):
    ax.set_facecolor(BG)
    ax.axvspan(*task_window, color="#1c1f26", zorder=0)
    ax.axvline(0, color="#9aa0a8", ls=(0, (2, 2)), lw=1.0, zorder=1)
    ax.axhline(0, color="#2a2d34", lw=0.8, zorder=1)
    ref = ref if ref is not None else _nice(np.nanmax(ubm_hi) * 0.7)
    ax.axhline(ref, color="#2f333b", lw=0.9, zorder=1)
    ax.text(t[0], ref, f"r = {ref:g}", color="#c9ced6", va="bottom", fontsize=11)
    ax.fill_between(t, ubm_lo, ubm_hi, color=color, alpha=0.28, lw=0, zorder=2)
    ax.plot(t, raw_mean, color="#c4c7cc", lw=1.4, zorder=3)
    ax.plot(t, ubm_mean, color=color, lw=2.6, zorder=4)
    ax.set_xticks([-2, 0, 2, 4]); ax.set_xticklabels(["−2 s", "onset", "2 s", "4 s"])
    ax.tick_params(colors="#aeb3bb", labelsize=12, length=0)
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlim(t[0], t[-1])


def _nice(x):
    if x <= 0:
        return 0.05
    e = 10 ** np.floor(np.log10(x))
    for m in (1, 2, 5, 10):
        if m * e >= x:
            return float(m * e)
    return float(10 * e)


def compose(panels: list[dict], out: str, title: str | None = None):
    """panels: dict(cond, brain=img, t, ubm=(mean, lo, hi), raw=mean, ref)."""
    n = len(panels)
    fig = plt.figure(figsize=(6.2 * n, 7.6), facecolor=BG)
    fig.text(0.02, 0.955, "—", color=PALETTE[panels[0]["cond"]], fontsize=22, va="center", weight="bold")
    fig.text(0.045, 0.955, "Universal Brain Model", color="#c9ced6", fontsize=15, va="center")
    fig.text(0.205 if n > 2 else 0.29, 0.955, "—  raw recording", color="#c4c7cc", fontsize=15, va="center")
    if title:
        fig.text(0.985, 0.955, title, color="white", fontsize=20, ha="right", va="center")
    for i, pnl in enumerate(panels):
        x0 = i / n
        c = PALETTE[pnl["cond"]]
        fig.text(x0 + 0.02, 0.87, LABEL[pnl["cond"]], color=c, fontsize=20, weight="bold")
        if pnl.get("sub"):
            fig.text(x0 + 0.02, 0.835, pnl["sub"], color="#8a8f98", fontsize=11)
        axb = fig.add_axes([x0 + 0.005, 0.33, 1 / n - 0.01, 0.50])
        axb.imshow(pnl["brain"]); axb.axis("off")
        axc = fig.add_axes([x0 + 0.02, 0.05, 1 / n - 0.04, 0.24])
        style_curve(axc, pnl["t"], *pnl["ubm"], pnl["raw"], c, ref=pnl.get("ref"))
    fig.savefig(out, dpi=110, facecolor=BG)
    plt.close(fig)
