"""Stage B: universal-brain-base embeddings for every non-speaking decision time of every run.

Variants: full128 (average ref) and full128_clean (EMG/EOG regressed out first).
Covert runs: intent onset = cue + subject's median overt start lag (no EMG ground truth).
Output per run: cache/emb/<variant>/<run>.npy (N,128,768 fp16 last-patch tokens), <run>_mean.npy,
<run>.tsv (sample table).   Usage: stageB_embed.py [subjects...]
"""
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import embed as E  # noqa: E402
from io_ds007591 import list_runs, load_run  # noqa: E402
from samples import build  # noqa: E402

OUT = os.path.join(HERE, "..", "cache", "emb")


def covert_lag(sub: str) -> float:
    d = pd.concat([pd.read_csv(os.path.join(HERE, "..", "cache", "onsets", f), sep="\t")
                   for f in os.listdir(os.path.join(HERE, "..", "cache", "onsets"))
                   if f.startswith(f"sub-{sub}_") and "task-overt" in f])
    d = d[(d.rep == 0) & (d.score >= 2.5)]
    return float(d.start.median())


def thin(df: pd.DataFrame) -> pd.DataFrame:
    near = (df.tte <= 3.0) | (df.t0_label == 1)
    far = ~near & (np.round(df.tau / 0.25).astype(int) % 2 == 0)
    return df[near | far].reset_index(drop=True)


def main():
    subs = sys.argv[1:] or [str(i) for i in range(1, 10)]
    paths = [p for p in list_runs() if os.path.basename(p).split("_")[0][4:] in subs]
    checked = False
    for p in paths:
        r = load_run(p)
        name = os.path.basename(p)[:-8]
        lag = covert_lag(r.subject) if r.condition == "covert" else None
        df = build(r, covert_lag=lag)
        if df.empty:
            continue
        df = thin(df[df.hz_bin >= 0])
        taus = df.tau.to_numpy()
        for variant, clean in (("full128", False), ("full128_clean", True)):
            d = os.path.join(OUT, variant)
            os.makedirs(d, exist_ok=True)
            fn = os.path.join(d, name + ".npy")
            if os.path.exists(fn):
                continue
            t0 = time.time()
            raw = E.to_raw(r, clean_emg=clean)
            if not checked:
                print("equivalence max|diff| official vs sliced:", E.check_equivalence(raw), flush=True)
                checked = True
            x, pos = E.processed(raw)
            out = E.encode(x, pos, taus)
            np.save(fn, out["last"])
            np.save(fn.replace(".npy", "_mean.npy"), out["mean"])
            df.to_csv(fn.replace(".npy", ".tsv"), sep="\t", index=False)
            print(f"{variant:14s} {name[:60]:60s} N={len(taus):5d} pos={int((df.t0_label==1).sum()):3d} "
                  f"{time.time()-t0:5.0f}s", flush=True)


if __name__ == "__main__":
    main()
