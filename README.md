# Can a brain foundation model tell you're about to speak?

Testing Meta's **Universal Brain Model** ([`facebook/universal-brain-base`](https://huggingface.co/facebook/universal-brain-base), 85M-parameter encoder, pretrained on 113k hours of EEG/MEG/iEEG/fMRI/fNIRS) on a problem it was never trained for: **detecting intent to speak from EEG**, in the 500 ms before speech starts. The model is used frozen, with linear readouts. Figures follow the style of Meta's own "where and when" plots.

<p align="center"><img src="post/05_brain_video.gif" width="620"><br>
<sub>Spoken speech, 9 participants. Electrodes brighten as the model gets better at telling "about to speak / speaking" from the same trial 2 s earlier. Cursor = time relative to speech onset. Full-quality video: <a href="post/05_brain_video.mp4">post/05_brain_video.mp4</a></sub></p>

![where and when](post/01_where_when.png)

> **Status: preliminary.** The controls below show that a large part of the signal can be explained by trial timing (time since the visual cue). Read the numbers as "what a frozen foundation model picks up in this paradigm", not as proof of a pure neural intent signal. See [Caveats](#caveats).

---

## Questions this experiment answers

**1. Can a frozen brain foundation model be used on an electrode layout it has never seen?**
Yes. The dataset uses a 128-electrode high-density grid over the left hemisphere, not a standard cap. Universal Brain only needs each electrode's 3D position. With the grid registered onto the fsaverage head, it produced usable embeddings with no fine-tuning, at about 50 eight-second windows/s for 128 channels on an NVIDIA DGX Spark (GB10).

**2. Is "about to speak" decodable from EEG before any sound?**
In this paradigm, yes for spoken words. Against the same trial 2 s earlier, decoding starts rising about 1.25 s before onset. In the -500..0 ms window it reaches r = 0.43 [95% CI 0.23, 0.63] with the model and r = 0.38 with raw band powers (9 participants, trained on one session and tested on a later one). Part of this is probably cue-locked rather than intent (Q6).

**3. Does the foundation model beat raw EEG features?**
Modestly, and only with the right readout. Per-channel embeddings (each compressed to 16 dimensions with PCA fitted on the training session) beat raw band powers at the intent window for spoken and imagined speech. Averaging the 128 channel embeddings into one vector did **worse** than raw features in the first test. The readout matters as much as the encoder.

**4. Is the signal just mouth-muscle activity leaking into the EEG?**
Mostly not, on the classical baseline (Stage A, 7 participants, AUC on a later session):

| | lip EMG + EOG only | EEG, all 128 ch | EEG with EMG/EOG regressed out |
|---|---|---|---|
| overt | 0.68 | 0.75 | 0.71 |
| minimally overt | 0.56 | 0.60 | 0.61 |

EEG beats the muscle-only control, and regressing the muscle and eye signals out costs little.

**5. Does it work with barely moving lips, or imagined speech?**
Barely moving lips: close to chance (r = 0.07, CI crosses 0). Imagined speech scores highest (r = 0.51), but it can't be trusted. With no muscle signal, its "onset" is the cue time plus a fixed delay, so cue-locked activity is likely. In addition, 2 of 9 participants (sub-2, sub-3) move their lips rhythmically during "imagined" speech, so imagined isn't a clean no-movement condition.

**6. How much is just timing? (the most important control)**
A lot. For sub-1 to sub-3, where cue times are known, a classifier using **only time since the cue** separates speech onsets from rest with AUC 0.96 (overt) and 0.90 (minimally overt). That's far above any EEG model (0.72-0.78). Speech timing is largely set by the cue in this task. The same-trial contrast removes trial-versus-rest state, but the onset and the 2-s-earlier windows still differ in time since the cue. So some of the build-up can be cue-locked activity. Separating that from intent needs the null-anchor control (next steps).

**7. Where on the grid is the information?**
Spread out, not focal. For spoken and imagined speech, nearly all 128 electrodes carry some information at the intent window. For barely moving lips, the few informative electrodes sit at the lower-front of the grid. After onset, the strongest electrodes are lower-front (consistent with face/jaw sensorimotor cortex, or residual muscle activity). This grid is a nominal layout, registered approximately, so no anatomical claim is made.

**8. Does the choice of negatives change the scientific claim?**
Completely. Speech windows against **rest** gave high r even 2 s before speech: the model learned "inside a trial". Speech windows against the **same trial 2 s earlier** give a flat start and then a rise.

![contrast matters](post/04_contrast_matters.png)

**9. With 2-4 electrodes?**
Classical baseline only so far: the best single electrode reaches AUC 0.73 (overt) against 0.75 for all 128. Greedy selection of 2-4 electrodes didn't improve on one, because of selection overfitting with about 60 onsets per run. Running the foundation model on 2-4 channels alone (re-encoded with only those electrodes in context) is not done yet.

---

## Data and method

**Dataset:** OpenNeuro [ds007591](https://openneuro.org/datasets/ds007591) (CC0), *Delineating neural contributions to EEG-based speech decoding* (Sato et al., [doi:10.1101/2024.05.09.591996](https://doi.org/10.1101/2024.05.09.591996)). 9 participants, 128-channel g.tec grid over the left hemisphere, 256 Hz. Five colour words, each repeated 5 times at a 1.25 s pace per trial, spoken overtly, minimally overtly or covertly. Calibration and online sessions per condition.

![grid](post/02_grid.png)

**Speech onset ground truth.** The microphone channel is noise, and the event windows are offset from speech for sub-1 to sub-3. Onsets were therefore fitted from the lip EMG: a 5-pulse comb (start and period free) per trial, with a fit score used to drop poor trials. The first pulse after silence is the intent onset.

![lip EMG](post/03_lip_emg_onsets.png)

**Pipeline**
1. `src/io_ds007591.py`: loading (EDF/EEGLAB), bipolar EMG/EOG, comb-fitted onsets.
2. `src/samples.py`: decision times, labels, time-to-onset.
3. `scripts/stageA.py`: classical baselines and controls (cue timer, EMG-only, band power on 1-128 channels, EMG-regressed EEG).
4. `src/embed.py`, `scripts/stageB_timecourse.py`: Universal Brain embeddings, using the official preprocessing (checked to match `processor(starts=…)` exactly). One 768-d token per channel per 0.5 s; the token order (channel-major) was verified by perturbation.
5. `scripts/where_when.py`: per-offset linear probes (Pearson r, as in Meta's blog), trained on calibration and tested on online, mean over participants with a 95% t-interval.
6. `src/metaviz.py`, `scripts/make_video.py`: Meta-style figures and video (pyvista off-screen, fsaverage).

## Caveats

- **Cue timing (Q6)** is the main confound. The "nothing happens" null-anchor control (same analysis anchored at random rest times) is not run yet.
- Imagined-speech onsets are cue-derived, not measured.
- Electrode positions are nominal and approximately registered.
- Small test sets: about 30-90 onsets per online run.

## Next steps

- Null-anchor control, and the same comparison with cue-time-matched negatives.
- Foundation model with only 2-4 channels in context.
- Time-to-onset prediction and decoding which of the 5 words is coming.

## Reproduce

```bash
uv venv -p 3.12 .venv
uv pip install --python .venv/bin/python -c constraints.txt \
  --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match \
  "universal-brain @ git+https://github.com/facebookresearch/universal-brain" matplotlib pyvista scikit-learn
./fetch_openneuro.sh ds007591 data/ds007591 sub-1/ 6        # repeat for sub-1..sub-9
.venv/bin/python scripts/validate_trains.py 1 2 3 4 5 6 7 8 9 # EMG onsets
.venv/bin/python scripts/plot_montage.py 1                    # registered grid positions
.venv/bin/python scripts/stageA.py 1 2 3 4 5 6 7
.venv/bin/python scripts/stageB_timecourse.py                 # GPU
WW_MODE=preintent .venv/bin/python scripts/where_when.py
.venv/bin/python scripts/make_video.py overt
```

The checkpoint defaults to `hf://facebook/universal-brain-base`; set `UB_CKPT=/path/to/local/checkpoint` to use a local copy. Torch pinned to `2.12.1+cu130`; `torchaudio` is not needed.

## Credits and licences

- Universal Brain Model: Meta FAIR (Banville et al., 2026), CC BY-NC 4.0.
- Dataset: Sato et al., OpenNeuro ds007591, CC0.
- fsaverage template via MNE-Python.
- Code in this repo: MIT.
