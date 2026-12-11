# eeg-intent: beyond binary intent-to-speak

Core question: detect "about to speak" from the -500..0 ms EEG window before speech onset, and ask what survives with 2-4 electrodes.
Start from that binary question, then push past it.

## Data
OpenNeuro ds007591 "Delineating neural contributions to EEG-based speech decoding"
- 9 subjects, 128 EEG ch, 5 color words (green, magenta, orange, violet, yellow)
- conditions: overt / minimally overt / covert; 5 repetitions x 1.25 s per trial
- MIC channel   -> turned out to be noise; speech onset taken from lip EMG instead
- lip EMG x2, EOG -> artifact regressors + "is it just muscle?" control
- 128 ch        -> search the best 2-4 channels, compare vs full cap (upper bound)

## Encoder
facebook/universal-brain-base (EEG tokenizer: 200 Hz, 0.1-75 Hz, 0.5 s tokens, 8 s context).
One token = 0.5 s of one channel == exactly the -500..0 ms intent window.
Frozen embeddings + small heads first; linear-probe -> fine-tune later.
Baselines: band-power + logistic regression, EEGNet. Foundation model must beat these to count.

## Tasks (ladder)
T0  Binary intent (-500..0 vs rest)              : baseline task
T1  Time-to-onset hazard over the next 1 s        : gives detection latency directly
T2  Condition: overt / minimal / covert / rest    : intent vs movement
T3  Which word is coming (1 of 5), EEG<->w2v-BERT/Llama contrastive retrieval
T4  Turn-taking fusion: EEG hazard x LLM text prior (simulated dialogue)

## Controls (the part that decides whether a result is real)
- Regress lip EMG + EOG out; report score with and without
- Covert condition: no movement, so anything that survives is closer to neural intent
- Channel ablation: frontal/temporal (EMG-prone) vs central (motor-planning) picks
- Leave-one-subject-out for cross-subject; chronological split within subject

## Visualisation (side-by-side panel)
[3D head, chosen electrodes coloured by gradient attribution] | [traces + sliding window + MIC onset] | [p(intent) / hazard timeline]
No cortical source maps: 2-4 electrodes cannot localise sources.
