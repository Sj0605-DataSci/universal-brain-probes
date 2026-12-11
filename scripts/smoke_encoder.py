"""Smoke test: universal-brain-base on a ds007591 run. Shapes, patch timing, GPU throughput."""
import os
import sys
import time

import mne
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from io_ds007591 import list_runs, load_run  # noqa: E402
from universal_brain import load_encoder, load_processor  # noqa: E402

CK = os.environ.get("UB_CKPT", "hf://facebook/universal-brain-base")
path = [p for p in list_runs() if "/sub-1/" in p and "task-overt_acq-calibration" in p][0]
r = load_run(path)
pos = np.load(os.path.join(os.path.dirname(__file__), "..", "cache", "uhd_pos_registered_head.npy"))
raw = r.raw.copy()
raw.set_montage(mne.channels.make_dig_montage(dict(zip(raw.ch_names, pos)), coord_frame="head"))
raw.set_eeg_reference("average", verbose="error")

picks = sys.argv[1].split(",") if len(sys.argv) > 1 else None
if picks:
    raw.pick(picks)
print("channels:", len(raw.ch_names))

t0 = time.time()
proc = load_processor(CK, device="eeg")
enc = load_encoder(CK, device="eeg").cuda().eval()
print(f"load {time.time()-t0:.1f}s  params {sum(p.numel() for p in enc.parameters())/1e6:.1f}M")

starts = list(np.arange(100.0, 100.0 + 64 * 0.25, 0.25))
t0 = time.time()
inputs = proc(raw, starts=starts, duration=8.0)
print(f"processor {time.time()-t0:.1f}s ->", {k: tuple(v.shape) for k, v in inputs.items()})
inputs = {k: v.cuda() for k, v in inputs.items()}
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    for _ in range(2):
        torch.cuda.synchronize(); t0 = time.time()
        tok = enc(**inputs)
        torch.cuda.synchronize()
        dt = time.time() - t0
print(f"encoder: {tuple(tok.shape)}  {dt*1e3:.0f} ms / 64 windows  ({64/dt:.0f} win/s)")
print("max mem GB", torch.cuda.max_memory_allocated() / 1e9)

# --- token-order probe: perturb last 0.5 s (100 samples @200 Hz) of channel 5 in window 0 ---
x = inputs["x"][:1].clone()
x2 = x.clone(); x2[0, 5, -100:] += 3.0
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    a = enc(x=x, channel_positions=inputs["channel_positions"][:1])
    b = enc(x=x2, channel_positions=inputs["channel_positions"][:1])
d = (a - b).float().norm(dim=-1)[0]  # (C*P,)
C = x.shape[1]; P = d.numel() // C
top = torch.topk(d, 5).indices.tolist()
print("P =", P, "top changed tokens:", top, "-> (ch,patch) channel-major:", [(i // P, i % P) for i in top],
      " patch-major:", [(i % C, i // C) for i in top])
print("median |d| other tokens:", d.median().item(), "max:", d.max().item())
