"""universal-brain-base embeddings for decision-time windows.

Processor is applied once to the whole recording (pretraining preprocessing: 200 Hz, 0.1-75 Hz,
notch, per-recording robust scaling, clamp 20), windows of 8 s ending at tau are sliced, and the
encoder returns (C*16, 768) tokens, channel-major (verified: token = ch*16 + patch). We keep:
  last[c]  = token (c, 15): the -500..0 ms patch of channel c
  prev[c]  = token (c, 14): -1000..-500 ms
  mean     = mean over all tokens
"""
from __future__ import annotations

import os

import mne
import numpy as np
import torch

from features import preprocess
from io_ds007591 import Run

CK = os.environ.get("UB_CKPT", "hf://facebook/universal-brain-base")
POS = os.path.join(os.path.dirname(__file__), "..", "cache", "uhd_pos_registered_head.npy")
SF = 200.0
CTX = 8.0
NP = 16

_MODEL = {}


def model():
    if not _MODEL:
        from universal_brain import load_encoder, load_processor

        _MODEL["proc"] = load_processor(CK, device="eeg")
        _MODEL["enc"] = load_encoder(CK, device="eeg").cuda().eval()
    return _MODEL["proc"], _MODEL["enc"]


def to_raw(run: Run, picks: list[str] | None = None, clean_emg: bool = False,
           reference: str = "average") -> mne.io.RawArray:
    """EEG as MNE Raw with registered positions. reference='average' (lab) or a channel name
    (device-realistic: one reference electrode on the patch, not counted in the 2-4)."""
    raw = run.raw.copy()
    if clean_emg:
        x = preprocess(run, clean_emg=True)  # already avg-referenced + filtered
        raw = mne.io.RawArray(x.astype(np.float64), raw.info.copy(), verbose="error")
    pos = np.load(POS)
    raw.set_montage(mne.channels.make_dig_montage(dict(zip(raw.ch_names, pos)), coord_frame="head"),
                    verbose="error")
    if reference == "average":
        raw.set_eeg_reference("average", verbose="error")
    else:
        raw.set_eeg_reference([reference], verbose="error")
    if picks is not None:
        raw.pick(picks)
    return raw


def processed(raw: mne.io.BaseRaw) -> tuple[torch.Tensor, torch.Tensor]:
    proc, _ = model()
    inp = proc(raw)  # whole recording
    return inp["x"][0], inp["channel_positions"][0]  # (C, T200), (C, 3)


@torch.no_grad()
def encode(x: torch.Tensor, pos: torch.Tensor, taus: np.ndarray, batch: int = 64,
           want_all: bool = False) -> dict[str, np.ndarray]:
    _, enc = model()
    n = int(CTX * SF)
    C = x.shape[0]
    last, prev, mean, allt = [], [], [], []
    for i in range(0, len(taus), batch):
        ends = np.round(taus[i:i + batch] * SF).astype(int)
        xb = torch.stack([x[:, e - n:e] for e in ends]).cuda().float()
        pb = pos.unsqueeze(0).expand(len(ends), -1, -1).cuda().float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            t = enc(x=xb, channel_positions=pb).float()  # (B, C*16, 768)
        t = t.view(len(ends), C, NP, -1)
        last.append(t[:, :, -1].half().cpu())
        prev.append(t[:, :, -2].half().cpu())
        mean.append(t.mean((1, 2)).half().cpu())
        if want_all:
            allt.append(t.half().cpu())
    out = dict(last=torch.cat(last).numpy(), prev=torch.cat(prev).numpy(), mean=torch.cat(mean).numpy())
    if want_all:
        out["all"] = torch.cat(allt).numpy()
    return out


def check_equivalence(raw: mne.io.BaseRaw, tau: float = 100.0) -> float:
    """Max abs diff between official proc(starts) windows and our whole-recording slice."""
    proc, _ = model()
    a = proc(raw, starts=[tau - CTX], duration=CTX)["x"][0]
    x, _ = processed(raw)
    e = int(round(tau * SF))
    b = x[:, e - int(CTX * SF):e]
    return float((a - b).abs().max())
