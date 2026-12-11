# Can a brain foundation model tell you're about to speak?

Assets in this folder:
`01_where_when.png` · `02_grid.png` · `03_lip_emg_onsets.png` · `04_contrast_matters.png` · `05_brain_video.mp4` (and a `.gif` copy)

---

## LinkedIn post

**Can a brain foundation model tell that you're about to speak, before you make a sound?**

I spent a day testing Meta's new Universal Brain Model, an 85M-parameter encoder pretrained on 113,000 hours of EEG, MEG, iEEG, fMRI and fNIRS. I used it on a problem it was never trained for: detecting *intent to speak* from EEG.

**The experiment**
• Data: an open dataset (OpenNeuro ds007591). 9 people wore a dense 128-electrode grid over the left-hemisphere speech areas and said colour words aloud, with barely moving lips, or only in their heads.
• Ground truth: I timed the real start of speech from the lip-muscle sensors.
• Model: universal-brain was used *frozen*. It turned each 8-second EEG window into embeddings, and a simple linear readout on top asked whether this window ends at a speech onset.
• Test: each person's model was trained on one recording session and tested on a later session.
• Comparison: the same readout on the raw EEG.
• Visuals: built in the style of Meta's own where-and-when figures.

**What it shows (early results)**
• For spoken words, the signal starts building **about 1.25 s before the first sound**. In the half-second before speech, the model's readout reaches r ≈ 0.43, against 0.38 for raw EEG.
• With barely moving lips the signal is close to zero. Honest negative result.
• Imagined speech scores highest, but I don't trust it yet. Without any muscle signal, its "onset" is just the cue time plus a fixed delay, so the model may partly be detecting the brain's response to the cue.
• The sobering control: in this task, *time since the visual cue alone* predicts when people speak almost perfectly (AUC 0.96), better than any EEG model. So part of the "build-up" is probably cue-locked activity, not pure intent. Separating the two is the next experiment.

**What I learned (beyond "check your data")**
1. **The comparison you choose decides what you measure.** My first version compared speech windows with rest periods. It looked great, but the curve was high even 2 s before speech: the model had learned "this person is in a trial," not "this person is about to talk." Comparing against the *same trial 2 s earlier* gave a flat baseline and then a rise. Same model, same data, a different scientific claim.
2. **How you read out a foundation model matters as much as the model.** Averaging the 128 channel embeddings into one vector did worse than raw EEG in my first try. Keeping per-channel embeddings, compressed to 16 dimensions each, made it beat raw.
3. **Every positive result needs the control that could fake it:** lip muscles alone, time since the cue, and a "nothing happens here" baseline. The last one is my next step, so treat the numbers above as preliminary.
4. **"Imagined" speech isn't always silent.** Two of the participants moved their lips rhythmically while "imagining." Imagined-speech studies need muscle checks per person.

**What the Meta model can do, from hands-on use**
✅ Works frozen on a 128-electrode layout it never saw. You give it the electrodes' 3D positions and it adapts.
✅ Takes 8-second windows and returns one embedding per channel per half-second, which happens to match a "−500 to 0 ms before speech" question exactly.
✅ Runs comfortably on a desktop GPU: about 50 windows/s for 128 channels on an NVIDIA DGX Spark.
✅ Gave a modest but real gain over raw features once the readout was right.
⚠️ It's an encoder, not an LLM. It doesn't read thoughts or produce text; you still design the task, the comparison and the controls.

Next: the "nothing happens here" control, then the hard version of the original question: what survives with only 2–4 electrodes?

#neuroscience #BCI #EEG #foundationmodels #MetaAI #machinelearning

---

## X / Twitter thread (8 posts)

**1/8** 🧵
Can a brain foundation model tell you're about to speak, before you make a sound?

I tested Meta's new Universal Brain Model (85M params, 113k hours of brain recordings) on intent-to-speak EEG. It wasn't trained for this task. Here's what happened 👇
🖼️ `05_brain_video.mp4`

**2/8**
Setup: an open dataset, 9 people, a dense 128-electrode grid over the left-hemisphere speech areas.

They said colour words three ways: aloud, with barely moving lips, or only in their heads.
🖼️ `02_grid.png`

**3/8**
Ground truth: the real moment speech starts, timed from lip-muscle sensors.

Five clean bursts per trial, about 1.26 s apart. The first burst after silence marks the start of speaking.
🖼️ `03_lip_emg_onsets.png`

**4/8**
Method: universal-brain frozen. Its EEG embeddings go into a simple linear readout.

Trained on one session, tested on a later one, and compared with the same readout on raw EEG. Figures follow Meta's own "where & when" style.
🖼️ `01_where_when.png`

**5/8**
Spoken words: the signal builds ~1.25 s before the first sound. Last 0.5 s: r ≈ 0.43 (model) vs 0.38 (raw EEG). Barely moving lips: ~0.

The catch: time since the cue alone predicts speech timing at AUC 0.96. Part of this is cue-locked, not pure intent.

**6/8**
Biggest lesson: your comparison *is* your claim.

Speech vs rest looked amazing, but it was high 2 s before speech. The model had learned "in a trial."

Speech vs the same trial 2 s earlier: flat, then rising. That's a real build-up toward speech.
🖼️ `04_contrast_matters.png`

**7/8**
Lesson 2: the readout matters as much as the model.

Averaging 128 channel embeddings did worse than raw EEG. Per-channel embeddings (16-d each) beat it.

Lesson 3: "imagined" speech isn't always silent. 2 participants moved their lips.

**8/8**
What the model can do:
✅ frozen, on an electrode layout it never saw
✅ ~50 windows/s on a DGX Spark
✅ modest real gain over raw EEG
⚠️ an encoder, not a mind-reader

Next: separate cue from intent, then the hard question: 2–4 electrodes?
