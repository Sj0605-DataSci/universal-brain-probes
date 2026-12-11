"""Off-screen 3D brain rendering with pyvista (no Qt): fsaverage scalp + pial cortex, electrodes
mapped from MNE head frame to fsaverage MRI with fsaverage-trans (the mapping universal-brain uses
for its MNI channel positions), optionally coloured by a per-channel value."""
from __future__ import annotations

import os

import mne
import numpy as np
import pyvista as pv

pv.OFF_SCREEN = True

_FS = None


def _fs():
    global _FS
    if _FS is None:
        fs_dir = mne.datasets.fetch_fsaverage(verbose="error")
        sd = os.path.dirname(fs_dir)
        surf = {}
        for hemi in ("lh", "rh"):
            rr, tris = mne.read_surface(os.path.join(fs_dir, "surf", f"{hemi}.pial"))
            surf[hemi] = (rr / 1000.0, tris)  # mm -> m, MRI (surface RAS)
        head = mne.read_bem_surfaces(os.path.join(fs_dir, "bem", "fsaverage-head.fif"), verbose="error")[0]
        trans = mne.read_trans(os.path.join(fs_dir, "bem", "fsaverage-trans.fif"))
        _FS = dict(sd=sd, pial=surf, head=(head["rr"], head["tris"]), trans=trans)
    return _FS


def register_patch(pos_head: np.ndarray, target_mri=(-0.060, -0.005, 0.030)) -> np.ndarray:
    """The ds007591 coordinates are a nominal flat UHD patch, not fiducial-registered digitisation.
    Translate the patch centroid to sit over `target_mri` (default: left ventral precentral /
    posterior IFG, fsaverage MRI metres), then push each electrode out along the ray from the head
    centre to the nearest scalp vertex. Returns head-frame positions (what MNE/universal-brain take)."""
    fs = _fs()
    t = fs["trans"]["trans"]
    pos = mne.transforms.apply_trans(t, pos_head)
    pos = pos - pos.mean(0) + np.asarray(target_mri)
    rr = fs["head"][0]
    centre = rr.mean(0)
    dirs = rr - centre
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    out = np.empty_like(pos)
    for i, p in enumerate(pos):
        d = (p - centre) / np.linalg.norm(p - centre)
        j = np.argmax(dirs @ d)
        out[i] = rr[j]
    return mne.transforms.apply_trans(np.linalg.inv(t), out)


def _mesh(rr, tris):
    faces = np.hstack([np.full((len(tris), 1), 3), tris]).astype(np.int64).ravel()
    return pv.PolyData(rr, faces)


def head_to_mri(pos_head: np.ndarray) -> np.ndarray:
    t = _fs()["trans"]  # head -> mri
    return mne.transforms.apply_trans(t, pos_head)


def render(pos_head: np.ndarray, values: np.ndarray | None = None, highlight: list[int] | None = None,
           views=("left", "front", "top"), size=(600, 520), cmap="inferno", clim=None,
           scalp_opacity=0.18, title: str | None = None) -> list[np.ndarray]:
    """Return one RGB image per view. values: per-electrode scalar (colours spheres);
    highlight: indices drawn large (e.g. the chosen 2-4 channels)."""
    fs = _fs()
    pos = head_to_mri(pos_head)
    imgs = []
    for view in views:
        p = pv.Plotter(off_screen=True, window_size=size)
        p.set_background("white")
        for hemi in ("lh", "rh"):
            p.add_mesh(_mesh(*fs["pial"][hemi]), color="#d9c5b2", smooth_shading=True, specular=0.2)
        p.add_mesh(_mesh(*fs["head"]), color="#f2d4c0", opacity=scalp_opacity, smooth_shading=True)
        cloud = pv.PolyData(pos)
        if values is not None:
            cloud["v"] = values
            p.add_mesh(cloud, scalars="v", render_points_as_spheres=True, point_size=11, cmap=cmap,
                       clim=clim, show_scalar_bar=False)
        else:
            p.add_mesh(cloud, color="#2b6cb0", render_points_as_spheres=True, point_size=9)
        if highlight:
            hp = pv.PolyData(pos[highlight])
            p.add_mesh(hp, color="#00c2a8", render_points_as_spheres=True, point_size=24)
        cam = {"left": [(-0.55, 0, 0.02), (0, 0, 0.02), (0, 0, 1)],
               "right": [(0.55, 0, 0.02), (0, 0, 0.02), (0, 0, 1)],
               "front": [(0, 0.55, 0.02), (0, 0, 0.02), (0, 0, 1)],
               "top": [(0, -0.02, 0.6), (0, -0.02, 0.0), (0, 1, 0)]}[view]
        p.camera_position = cam
        if title:
            p.add_text(f"{title} ({view})", font_size=9, color="black")
        imgs.append(p.screenshot(return_img=True))
        p.close()
    return imgs
