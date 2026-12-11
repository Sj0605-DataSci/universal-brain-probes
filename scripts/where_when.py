"""Meta-style 'where & when' for intent-to-speak, per condition.

WHEN : for each offset delta in -2..+4 s, linear probe 'onset+delta window' vs 'rest window',
       train on a subject's calibration run, test on its online run; score = Pearson r between
       predicted probability and label (as Meta's blog). Model = universal-brain last-patch token
       per channel, PCA->16 (fit on calibration), all channels (128x16); raw = log band power + slow potential of all 128 channels.
       Curve = mean over subjects, band = 95% t-interval over subjects.
WHERE: per electrode, probe on that electrode's token at delta = 0 (the -500..0 ms window);
       r averaged over subjects.
Outputs results/where_when_<cond>.npz and figs/where_when.png
"""
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
TC = os.path.join(HERE, "..", "cache", "tc")
RES = os.path.join(HERE, "..", "results")
DELTAS = np.round(np.arange(-2.0, 4.0001, 0.25), 2)
NEG = (-2.0, -1.75)  # same-trial pre-intent windows: engaged, waiting, not yet preparing
MODE = os.environ.get("WW_MODE", "preintent")  # 'preintent' (main) or 'rest' (state contrast)


def probe_r(Xa, ya, Xb, yb, C=0.05):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000))
    m.fit(Xa, ya)
    p = m.predict_proba(Xb)[:, 1]
    return float(np.corrcoef(p, yb)[0, 1])


def load(fn):
    d = np.load(fn, allow_pickle=True)
    return {k: d[k] for k in d.files}


def subject_curves(pair):
    """pair = (calibration npz, online npz) -> dict(when_ubm, when_raw (len DELTAS), where (128,))"""
    A, B = load(pair[0]), load(pair[1])
    out = {"when_ubm": [], "when_raw": []}
    from sklearn.decomposition import PCA

    ua, ub = A["ubm"].astype(np.float32), B["ubm"].astype(np.float32)
    N, C, D = ua.shape
    rng = np.random.default_rng(0)
    fit_rows = ua.reshape(-1, D)[rng.choice(N * C, min(60000, N * C), replace=False)]
    pca = PCA(16, random_state=0).fit(fit_rows)  # calibration only
    ua = pca.transform(ua.reshape(-1, D)).reshape(N, C, 16)
    ub = pca.transform(ub.reshape(-1, D)).reshape(len(B["y"]), C, 16)
    ra, rb = A["raw"].reshape(len(A["y"]), -1), B["raw"].reshape(len(B["y"]), -1)
    ma, mb = ua.reshape(N, -1), ub.reshape(len(B["y"]), -1)
    if MODE == "rest":
        resta, restb = A["y"] == 0, B["y"] == 0
    else:
        resta = (A["y"] == 1) & np.isin(A["delta"], NEG)
        restb = (B["y"] == 1) & np.isin(B["delta"], NEG)
    lab_a = np.where(resta, 0, 1); lab_b = np.where(restb, 0, 1)
    for d in DELTAS:
        if d in NEG:
            out["when_ubm"].append(np.nan); out["when_raw"].append(np.nan); continue
        ia = resta | ((A["y"] == 1) & np.isclose(A["delta"], d))
        ib = restb | ((B["y"] == 1) & np.isclose(B["delta"], d))
        if lab_a[ia].sum() < 10 or lab_b[ib].sum() < 5:
            out["when_ubm"].append(np.nan); out["when_raw"].append(np.nan); continue
        out["when_ubm"].append(probe_r(ma[ia], lab_a[ia], mb[ib], lab_b[ib], C=0.005))
        out["when_raw"].append(probe_r(ra[ia], lab_a[ia], rb[ib], lab_b[ib], C=0.005))
    ia = resta | ((A["y"] == 1) & np.isclose(A["delta"], 0.0))
    ib = restb | ((B["y"] == 1) & np.isclose(B["delta"], 0.0))
    out["where"] = np.array([probe_r(ua[ia, c], lab_a[ia], ub[ib, c], lab_b[ib], C=0.1) for c in range(C)])
    out["where_raw"] = np.array([probe_r(A["raw"][ia, c], lab_a[ia], B["raw"][ib, c], lab_b[ib], C=0.1)
                                 for c in range(ua.shape[1])])
    return {k: np.asarray(v) for k, v in out.items()}


def ci(x):
    x = np.asarray(x, float)
    m = np.nanmean(x, 0)
    n = np.sum(np.isfinite(x), 0)
    se = np.nanstd(x, 0, ddof=1) / np.sqrt(np.maximum(n, 1))
    h = se * stats.t.ppf(0.975, np.maximum(n - 1, 1))
    return m, m - h, m + h


def main():
    import metaviz as M

    conds = ["overt", "minimallyovert", "covert"]
    panels = []
    pos = np.load(os.path.join(HERE, "..", "cache", "uhd_pos_registered_head.npy"))
    for cond in conds:
        pairs, subs = [], []
        for fa in sorted(glob.glob(os.path.join(TC, f"*task-{cond}_acq-calibration_run-01.npz"))):
            fb = fa.replace("acq-calibration", "acq-online")
            if os.path.exists(fb):
                pairs.append((fa, fb)); subs.append(os.path.basename(fa).split("_")[0])
        if not pairs:
            continue
        with ProcessPoolExecutor(min(8, len(pairs))) as ex:
            res = list(ex.map(subject_curves, pairs))
        U = np.stack([r["when_ubm"] for r in res]); R = np.stack([r["when_raw"] for r in res])
        W = np.stack([r["where"] for r in res]); WR = np.stack([r["where_raw"] for r in res])
        np.savez(os.path.join(RES, f"where_when_{MODE}_{cond}.npz"), when_ubm=U, when_raw=R, where=W,
                 where_raw=WR, deltas=DELTAS, subjects=np.array(subs))
        um, ul, uh = ci(U)
        rm = np.nanmean(R, 0)
        w = np.nanmean(W, 0)
        k0 = int(np.argmin(np.abs(DELTAS)))
        print(f"{cond:15s} n={len(subs)} ({','.join(subs)})  r@-0.5..0: ubm {um[k0]:.3f} [{ul[k0]:.3f},{uh[k0]:.3f}]  "
              f"raw {rm[k0]:.3f}  | peak ubm {np.nanmax(um):.3f} at {DELTAS[np.nanargmax(um)]:+.2f}s  "
              f"| where max r {np.nanmax(w):.3f} ({np.sum(w > 0)} ch > 0)", flush=True)
        img = M.brain_image(pos, w, M.PALETTE[cond], rmax=float(np.nanpercentile(w, 95)) if np.any(w > 0) else None)
        panels.append(dict(cond=cond, brain=img, t=DELTAS, ubm=(um, ul, uh), raw=rm,
                           sub=f"{len(subs)} participants · train calibration → test online run"))
    M.compose(panels, os.path.join(HERE, "..", "figs", f"where_when_{MODE}.png"),
              title="Intent to speak" + ("  (vs rest: state)" if MODE == "rest" else ""))
    print(f"saved figs/where_when_{MODE}.png")


if __name__ == "__main__":
    main()
