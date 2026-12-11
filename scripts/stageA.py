"""Stage A: classical baselines + controls + 2-4 channel search for T0 (binary intent).

Per subject x condition (overt, minimallyovert): train on calibration run, test on online run.
Models (logistic regression, balanced): cue-timer | EMG+EOG | EEG best-1..4 channels (greedy on
calibration CV) | EEG all 128 | same EEG with EMG/EOG regressed out.
Usage: stageA.py [subjects...]   -> results/stageA.csv, results/stageA_channels.json
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from features import aux_features, preprocess, window_features  # noqa: E402
from io_ds007591 import list_runs, load_run  # noqa: E402
from samples import build  # noqa: E402

FEAT = os.path.join(HERE, "..", "cache", "featA")
RES = os.path.join(HERE, "..", "results")
os.makedirs(FEAT, exist_ok=True); os.makedirs(RES, exist_ok=True)


def run_features(path: str) -> str:
    fn = os.path.join(FEAT, os.path.basename(path)[:-8] + ".npz")
    if os.path.exists(fn):
        return fn
    r = load_run(path)
    df = build(r)
    df = df[df.t0_label >= 0].reset_index(drop=True)
    sf = r.raw.info["sfreq"]
    taus = df.tau.to_numpy()
    eeg = window_features(preprocess(r), sf, taus)
    eeg_c = window_features(preprocess(r, clean_emg=True), sf, taus)
    aux = aux_features(r, taus)
    cues = r.events.onset.to_numpy()
    grp = np.searchsorted(cues, taus)
    np.savez_compressed(fn, eeg=eeg, eeg_clean=eeg_c, aux=aux, y=df.t0_label.to_numpy(),
                        since_cue=df.since_cue.to_numpy(), group=grp, tau=taus,
                        ch=np.array(r.raw.ch_names))
    return fn


def lr(C=0.1):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000))


def cv_auc(X, y, g, C=0.1, k=5):
    s = np.zeros(len(y))
    for tr, te in GroupKFold(k).split(X, y, g):
        s[te] = lr(C).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return roc_auc_score(y, s)


def boot_ci(y, s, n=500, seed=0):
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    a = [roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))],
                       np.r_[s[rng.choice(pos, len(pos))], s[rng.choice(neg, len(neg))]]) for _ in range(n)]
    return np.percentile(a, [2.5, 97.5])


def fit_test(Xa, ya, Xb, yb, C=0.1):
    m = lr(C).fit(Xa, ya)
    s = m.predict_proba(Xb)[:, 1]
    lo, hi = boot_ci(yb, s)
    return roc_auc_score(yb, s), lo, hi


def greedy_channels(E, y, g, kmax=4):
    """E: (N, C, F). Forward selection on calibration grouped-CV AUC."""
    C = E.shape[1]
    single = np.array([cv_auc(E[:, c], y, g) for c in range(C)])
    chosen = [int(np.argmax(single))]
    cand = list(np.argsort(single)[::-1][:24])  # search among top-24 singles for speed
    while len(chosen) < kmax:
        best = max((c for c in cand if c not in chosen),
                   key=lambda c: cv_auc(E[:, chosen + [c]].reshape(len(y), -1), y, g))
        chosen.append(int(best))
    return chosen, single


def evaluate(sub: str, cond: str, paths: dict) -> tuple[list, dict]:
    A, B = (np.load(run_features(paths[k])) for k in ("calibration", "online"))
    ya, yb, ga = A["y"], B["y"], A["group"]
    rows, info = [], {}

    def add(model, res, n_ch=None):
        auc, lo, hi = res
        rows.append(dict(subject=sub, cond=cond, model=model, n_ch=n_ch, auc=auc, ci_lo=lo, ci_hi=hi,
                         n_pos_test=int(yb.sum()), n_neg_test=int((1 - yb).sum())))

    if sub in ("1", "2", "3"):  # sub-4+ events are speech-aligned: no cue time exists
        ca, cb = (np.minimum(np.nan_to_num(d["since_cue"], posinf=30.0), 30.0)[:, None] for d in (A, B))
        # flexible timer: one-hot 0.5 s bins of time-since-cue (lets LR learn any lag profile)
        bins = np.arange(0, 30.5, 0.5)
        oa, ob = (np.eye(len(bins))[np.clip(np.digitize(c[:, 0], bins) - 1, 0, len(bins) - 1)] for c in (ca, cb))
        add("cue_timer", fit_test(oa, ya, ob, yb, C=1.0))
    add("emg_eog", fit_test(A["aux"], ya, B["aux"], yb))
    for key, tag in (("eeg", "eeg"), ("eeg_clean", "eeg_clean")):
        Ea, Eb = A[key], B[key]
        chosen, single = greedy_channels(Ea, ya, ga)
        for k in range(1, 5):
            sel = chosen[:k]
            add(f"{tag}_greedy", fit_test(Ea[:, sel].reshape(len(ya), -1), ya, Eb[:, sel].reshape(len(yb), -1), yb), k)
        add(f"{tag}_all128", fit_test(Ea.reshape(len(ya), -1), ya, Eb.reshape(len(yb), -1), yb, C=0.005), 128)
        info[tag] = dict(chosen=[str(A["ch"][c]) for c in chosen], single_auc=single.round(3).tolist())
    return rows, info


def main():
    subs = sys.argv[1:] or [str(i) for i in range(1, 10)]
    jobs = {}
    for p in list_runs():
        b = os.path.basename(p)
        sub = b.split("_")[0][4:]
        cond = b.split("task-")[1].split("_")[0]
        acq = b.split("acq-")[1].split("_")[0]
        if sub in subs and cond in ("overt", "minimallyovert") and "run-01" in b:
            jobs.setdefault((sub, cond), {})[acq] = p
    jobs = {k: v for k, v in jobs.items() if {"calibration", "online"} <= v.keys()}
    with ProcessPoolExecutor(8) as ex:  # feature extraction in parallel
        list(ex.map(run_features, [p for v in jobs.values() for p in v.values()]))
    allrows, allinfo = [], {}
    with ProcessPoolExecutor(8) as ex:
        futs = {k: ex.submit(evaluate, k[0], k[1], v) for k, v in jobs.items()}
        for k, f in futs.items():
            rows, info = f.result()
            allrows += rows; allinfo[f"sub-{k[0]}_{k[1]}"] = info
            print(pd.DataFrame(rows).pivot_table(index="model", columns="n_ch", values="auc", dropna=False).round(3)
                  .to_string(), f"\n^ sub-{k[0]} {k[1]}\n", flush=True)
    df = pd.DataFrame(allrows)
    df.to_csv(os.path.join(RES, "stageA.csv"), index=False)
    json.dump(allinfo, open(os.path.join(RES, "stageA_channels.json"), "w"), indent=1)
    df["model_k"] = df.model + df.n_ch.map(lambda n: "" if pd.isna(n) else f"_{int(n)}")
    print(df.pivot_table(index=["subject", "cond"], columns="model_k", values="auc").round(3).to_string())


if __name__ == "__main__":
    main()
