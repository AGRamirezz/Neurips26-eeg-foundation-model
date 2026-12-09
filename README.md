# NeurIPS 2026 EEG/EMG Foundation Model Challenge

Our work for the [EEG/EMG Foundation Challenge 2026](https://neural-interfaces26.github.io/),
run at the NeurIPS Brain & Body Workshop. The challenge asks for biosignal decoding models
that generalize beyond the conditions they were trained on, across four tracks. The
competition has closed; this repository holds what we built, what we measured, and what we
learned. Final leaderboard standings are not recorded here.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/track2_overview_dark.png">
    <img alt="Overview of the Track 2 approach: a stream of 4-second EEG windows, per-session alignment, a frozen pretrained encoder with LoRA or a classic covariance + LDA route, and one label per window; below, what carried over to people the model had never seen." src="docs/figures/track2_overview_light.png" width="100%">
  </picture>
</p>

<p align="center"><em>Track 2 in one picture: the pipeline we tested and what carried over to people the model had
never seen. Held-out-people folds, single runs, so small gaps are noise. Per-track detail is below.</em></p>

## The tracks

| # | Track | Generalization shift | Sealed-phase input | Metric |
|---|-------|----------------------|--------------------|--------|
| 01 | EEG-to-Image | New people and sessions | About 32-channel Emotiv EEG (Alljoined-style) | Top-5 retrieval, subject-aggregated |
| 02 | BCI decoding | New people and sessions | 41-channel EEG (PROTEUS), 3 cued commands, streamed one window at a time | Balanced accuracy |
| 03 | Sleep onset | New sleepers | 4-channel Muse EEG, 5-s windows streamed from the recording start | Weighted binned MAE (seconds) |
| 04 | EMG-to-Pose | New people, sessions and movements | 16-channel wrist sEMG at 2 kHz | Mean angular error (degrees) |

The warm-up phase closed Nov 1 2026 and the sealed phase ran Nov 5 – Nov 21 2026.

## Approach

Start from publicly pretrained encoders rather than pretraining from scratch, adapt them with
parameter-efficient fine-tuning where that helps, and judge every change on local
leave-people-out folds that score the competition's own metric and stream through the real
solver. A measured submission on every track came before any tuning.

## What we found

The notebooks open with a dated status note; the summaries below are the short version.

- The local evaluation was the most useful tool, and it was not always right. On Tracks 2
  and 3 the leave-people-out folds predicted the sealed score within about 1 point (Track 3:
  45.27 s on folds, 46.09 s sealed). On Track 1 (a local 5.8% per window against a sealed score
  at chance) and Track 4 (13.4° locally, about 17° sealed) they did not, and we did not resolve
  why: a harder shift to new people and sessions, or a mismatch in our rebuilt pipeline, which
  the hidden sealed logs could not tell apart.
- Scale and per-session structure mattered more than model size. Track 2's largest gain was
  per-session normalisation; Track 4's input-unit bug (the harness supplies microvolts) was
  fixed with a solver that detects volts or microvolts, though it was not the main cause of the
  gap.
- A big pretrained model was not automatically better. On Track 2, a covariance + LDA
  classifier tied a 72M-parameter REVE on unseen people. On Track 1, a 1.3M-parameter
  EEGNet-style network beat REVE. On Track 3, a frozen REVE encoder with a small regularised
  head did beat hand features (46.71 s against 49.72 s).
- Parameter-efficient fine-tuning gave small, hard-to-verify gains. LoRA added about 1.4 s
  on Track 3 and about 0.2° locally and nothing sealed on Track 4. Overfitting, not capacity, was
  the main enemy where we measured it; a small train/held-out gap meant nothing when the
  training loss never left chance.

### Per track

**Track 1, EEG-to-image.** Frozen REVE with ridge and contrastive heads, REVE + LoRA (attention
and feed-forward adapters, per-electrode and order-free heads), the organisers' EEGNet recipe,
an ImageNet ResNet on the raw EEG, and a wider two-stage EEGNet-style network, on Alljoined-1.6M,
THINGS-EEG2 and THINGS-EEG1. Copying the harness's preprocessing and the organisers' contrastive
loss turned chance-level REVE runs into a model that learns. Mean pooling over electrodes
destroyed the signal because REVE's tokens are per electrode, and the stock EEGNet's small output
layer caps rank. Two sealed entries, both near chance (leaders about twice that).

**Track 2, BCI.** REVE + LoRA with a per-electrode head, a covariance → tangent-space → LDA
classifier with a causal per-session reference, PSD-map CNNs, BCI-domain pretraining on MOABB,
and a noise-plus-shuffle augmented copy. Folds predicted both sealed scores (REVE 0.449 sealed,
covariance LDA 0.528), and neither approached the board's leaders at about 0.8. MOABB pretraining
did not transfer; the augmented copy added nothing on unseen people. One declared leading entry
used Riemannian alignment plus participant recognition; we never tested per-person models.

**Track 3, sleep onset.** A ladder on five people-held-out folds, in seconds: constant 61.6,
elapsed-time-only 56.4, gradient boosting on band-power features 49.72, a GRU on the same
features 51.30 (overfit), frozen REVE + small GRU 46.71, REVE with LoRA on the top four blocks
trained jointly with the head 45.27. The fold ruler predicted the first sealed score (46.09 s)
within about 1 s. Later organiser rule changes (removed opening minutes) were not re-tested.

**Track 4, EMG-to-pose.** Meta's pretrained VEMG2Pose (zero-shot 13.68° on our validation
people, full fine-tune 13.36°, LoRA 13.47°, LoRA + augmentation 13.38–13.40°) reached about
17° on the sealed board in every variant, so the extra training moved nothing there. Organisers
said the sealed data has the same format and preprocessing and called session shift "very hard".
Our validation people cover all movement types while the scored test holds out types, so the local
number was optimistic. An untouched-checkpoint control zip was built but its result is not
recorded here.

## Repository layout

```
notebooks/       track<N>_<step>_<name>; each opens with a dated status note
  common_acquire.ipynb              small fetch per track into Drive, verified, with a manifest
  track1_01 ... track1_14           Track 1: prepare, features, heads, diagnostics, EEGNet, REVE + LoRA, Alljoined
  track2_01 ... track2_06           Track 2: prepare, EEGNet, sealed-like evaluation, MOABB stage 1, covariance + LDA, augmented REVE
  track3_01 ... track3_06           Track 3: Sleep-EDF history, Muse prepare, gradient boosting, GRU, REVE + GRU
  track4_01_prepare                 emg2pose: a balanced 2.5 GB sample across people, movements and hands
  track4_02_eegnet                  the organisers' EEGNet pose regressor (baseline)
  track4_03_vemg2pose               Meta's pretrained VEMG2Pose: zero-shot, fine-tune, package
  track4_04_vemg2pose_lora          LoRA adapters on the VEMG2Pose encoder
  track4_05_zip_from_weights        rebuild a submission zip from saved weights, no training
  track4_06_vemg2pose_lora_aug      LoRA + augmentation, then retrain on all people
src/
  tracks.py     per-track config: task, metric, expected channels and rate, references
  acquire.py    verification checks and the on-disk manifest
  datastore.py  inventory of what is already downloaded, and top-up planning
  miniload.py   byte-budget record selection, and the run-based split track 1 needs
  subset.py     split-aware subsetting that preserves each track's held-out axis
  harness.py    local stand-in for the competition harness, plus the track metrics
  eeg_masking.py  electrode-and-time mask generator for EEG fine-tuning (after a masking preprint)
solvers/        one submission.py source per track and model, flat-zipped with its weights
```

Training ran on Colab (A100 or T4) with data on Google Drive under one directory per track.
Notebooks are self-contained: upload one file and run it. The solvers' source also lives inside
each packaging notebook as an embedded string; the files in `solvers/` are the source of truth.

## Data and licensing

No datasets or model weights are redistributed here. Each corpus keeps its original license
and is obtained from its own source; several are access-gated or non-commercial (for example
emg2pose and Meta's VEMG2Pose checkpoint under CC-BY-NC-SA-4.0, NEMAR `nm000287` under
CC BY-NC-SA 4.0, and the gated REVE checkpoint under its authors' terms). Check the terms of any
dataset or checkpoint before using it.

The brain icon in the overview figure is `brain-circuit` from [Lucide](https://lucide.dev) (ISC licence).

## Status

The competition has closed. This repository is kept as a record of the work.
