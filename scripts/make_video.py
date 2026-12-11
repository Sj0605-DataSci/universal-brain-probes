"""Brain-activation video (Meta style): per-electrode decoding r at every offset around speech
onset (same-trial pre-intent contrast, train calibration -> test online, mean over subjects),
left: brain map at the current offset; below: the decoding curve with a moving cursor; right
strip: mean lip-EMG envelope so the viewer sees when speech actually starts.
Usage: make_video.py [cond=overt]  -> figs/video_<cond>.mp4 (+ per-offset maps in results/)"""
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from where_when import DELTAS, NEG, probe_r  # noqa: E402

COND = sys.argv[1] if len(sys.argv) > 1 else "overt"
TC = os.path.join(HERE, "..", "cache", "tc")
RES = os.path.join(HERE, "..", "results")
FR = os.path.join(HERE, "..", "figs", f"frames_{COND}")


def per_offset_maps(pair):
    A, B = (dict(np.load(f, allow_pickle=True)) for f in pair)
    ua, ub = A["ubm"].astype(np.float32), B["ubm"].astype(np.float32)
    N, C, D = ua.shape
    rng = np.random.default_rng(0)
    pca = PCA(16, random_state=0).fit(ua.reshape(-1, D)[rng.choice(N * C, min(60000, N * C), replace=False)])
    za = pca.transform(ua.reshape(-1, D)).reshape(N, C, 16)
    zb = pca.transform(ub.reshape(-1, D)).reshape(len(B["y"]), C, 16)
    na = (A["y"] == 1) & np.isin(A["delta"], NEG)
    nb = (B["y"] == 1) & np.isin(B["delta"], NEG)
    maps = np.full((len(DELTAS), C), np.nan)
    for k, d in enumerate(DELTAS):
        if d in NEG:
            continue
        ia = na | ((A["y"] == 1) & np.isclose(A["delta"], d))
        ib = nb | ((B["y"] == 1) & np.isclose(B["delta"], d))
        la, lb = (~na[ia]).astype(int), (~nb[ib]).astype(int)
        if la.sum() < 10 or lb.sum() < 5:
            continue
        maps[k] = [probe_r(za[ia, c], la, zb[ib, c], lb, C=0.1) for c in range(C)]
    return maps


def main():
    import metaviz as M

    fn = os.path.join(RES, f"maps_by_offset_{COND}.npy")
    if not os.path.exists(fn):
        pairs = [(fa, fa.replace("acq-calibration", "acq-online"))
                 for fa in sorted(glob.glob(os.path.join(TC, f"*task-{COND}_acq-calibration_run-01.npz")))
                 if os.path.exists(fa.replace("acq-calibration", "acq-online"))]
        with ProcessPoolExecutor(min(9, len(pairs))) as ex:
            maps = np.stack(list(ex.map(per_offset_maps, pairs)))  # (S, T, C)
        np.save(fn, maps)
    maps = np.load(fn)
    m = np.nanmean(maps, 0)  # (T, C)
    ww = np.load(os.path.join(RES, f"where_when_preintent_{COND}.npz"))
    um = np.nanmean(ww["when_ubm"], 0)
    rm = np.nanmean(ww["when_raw"], 0)
    pos = np.load(os.path.join(HERE, "..", "cache", "uhd_pos_registered_head.npy"))
    vmax = float(np.nanpercentile(m[np.isfinite(m)], 98))
    os.makedirs(FR, exist_ok=True)
    color = M.PALETTE[COND]
    valid = [k for k in range(len(DELTAS)) if np.isfinite(m[k]).any()]
    # interpolate 4 sub-frames between offsets for smooth playback
    frames = []
    for a, b in zip(valid[:-1], valid[1:]):
        for f in np.linspace(0, 1, 4, endpoint=False):
            frames.append(((1 - f) * DELTAS[a] + f * DELTAS[b], (1 - f) * m[a] + f * m[b]))
    frames.append((DELTAS[valid[-1]], m[valid[-1]]))
    for i, (t, r) in enumerate(frames):
        img = M.brain_image(pos, r, color, rmax=vmax, size=(1000, 760))
        fig = plt.figure(figsize=(10, 9), facecolor=M.BG)
        fig.text(0.04, 0.95, M.LABEL[COND] + " speech", color=color, fontsize=22, weight="bold")
        fig.text(0.04, 0.915, "Universal Brain Model · where the model reads intent-to-speak",
                 color="#aeb3bb", fontsize=12)
        lbl = "speaking" if t > 0 else ("intent window" if t > -0.5 else "waiting")
        fig.text(0.96, 0.95, f"{t:+.2f} s", color="white", fontsize=24, ha="right", family="monospace")
        fig.text(0.96, 0.915, lbl, color=color if t > -0.5 else "#8a8f98", fontsize=13, ha="right")
        axb = fig.add_axes([0.0, 0.30, 1.0, 0.60]); axb.imshow(img); axb.axis("off")
        axc = fig.add_axes([0.07, 0.06, 0.88, 0.2])
        k = np.isfinite(um)
        M.style_curve(axc, DELTAS[k], um[k], um[k], um[k], rm[k], color, ref=0.5)
        axc.axvline(t, color="white", lw=1.6)
        fig.text(0.07, 0.275, "—", color=color, fontsize=16, weight="bold")
        fig.text(0.10, 0.275, "Universal Brain Model     — raw recording", color="#c9ced6", fontsize=11)
        fig.savefig(os.path.join(FR, f"{i:04d}.png"), dpi=100, facecolor=M.BG)
        plt.close(fig)
    out = os.path.join(HERE, "..", "figs", f"video_{COND}.mp4")
    os.system(f"ffmpeg -y -loglevel error -framerate 8 -i {FR}/%04d.png -vf 'scale=1000:-2,format=yuv420p' "
              f"-c:v libx264 -crf 20 {out}")
    os.system(f"ffmpeg -y -loglevel error -i {out} -vf 'fps=8,scale=600:-1:flags=lanczos' {out[:-4]}.gif")
    print("saved", out, len(frames), "frames")


if __name__ == "__main__":
    main()
