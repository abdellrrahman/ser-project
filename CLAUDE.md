# Speech Emotion Recognition (EED475 Project 11)

## Context for Claude Code
- Course: EED475 Fundamentals of Deep Learning.
- Goal: classify emotion from speech audio with deep learning, plus a live mic demo.
- Owner is a CS student learning Claude Code. Explain each new concept in 2 to 3 lines when you introduce it.
- Work in small steps. After each step, run the code and show the result before moving on.
- Never use em dashes in comments, docs, or reports.

## Team and workflow
- Team of 3. Each person owns one part and works on their own branch.
- Person A (data): download, EDA notebook, `dataset.py`, `features.py`, cached spectrograms.
- Person B (models): `models.py`, `train.py`, `evaluate.py`, results table and figures.
- Person C (demo and report): `app/demo.py`, README, report, presentation.
- Shared repo on GitHub. `data/` and `outputs/checkpoints/` stay out of git (add to `.gitignore`).
- Person A shares the processed `.npy` files through Google Drive so B does not wait on raw data.
- Merge to `main` only when the code runs. Keep pull requests small.
- Scope rule: finish Must Have before touching Nice to Have.

## Scope
- Must have: frozen WavLM Large + our own classifier (main model), CNN+LSTM and plain CNN trained from scratch as comparison rows, confusion matrix, Gradio demo, report.
- TA advice: try CNN+LSTM first, look at how others train their models and do something similar. On 2026-12-15 the TA approved a pretrained model with our own classifier on top. Pick the final model by val macro F1; save a resumable checkpoint every epoch; sanity run 2 to 3 epochs before long runs.
- Nice to have: CREMA-D, fine-tuning a pretrained model on Kaggle. Do not spend more time tuning the from-scratch models.
- Imbalance: class weights only. The TA's two-stage model (neutral vs other, then emotion) was considered and not adopted (stage-1 errors cannot be fixed, 1:14 imbalance, no help for calm vs neutral).

## Hardware and environment
- Local machine, NVIDIA GTX 1650 (4 GB VRAM).
- Python 3.11, virtual env in `.venv`.
- PyTorch with CUDA. Verify with `python -c "import torch; print(torch.cuda.is_available())"`.
- Keep VRAM use under 3.5 GB. Start batch size at 32, drop to 16 on OOM.
- Frozen WavLM Large runs locally (about 2 min for all clips, 1.4 GB VRAM). Use 32-bit floats: 16-bit autocast gave NaN features.
- Fine-tuning large models goes to Kaggle notebooks (free T4/P100), not local.

## Dataset
- RAVDESS speech audio: https://zenodo.org/records/1188976 (file `Audio_Speech_Actors_01-24.zip`).
- 24 actors, 1440 wav files, 8 emotions.
- Filename pattern: `modality-channel-emotion-intensity-statement-repetition-actor.wav`
- Emotion code (3rd field): 01 neutral, 02 calm, 03 happy, 04 sad, 05 angry, 06 fearful, 07 disgust, 08 surprised.
- Actor (last field): odd = male, even = female.
- Split by actor, not by file, to avoid speaker leakage. Suggested: actors 1 to 18 train, 19 to 21 val, 22 to 24 test.
- Optional second dataset later: CREMA-D (needs registration form).

## Project structure
```
ser-project/
  CLAUDE.md
  README.md
  requirements.txt
  data/
    raw/            # unzipped RAVDESS, never edited
    processed/      # cached mel spectrograms (.npy) + metadata.csv
  src/
    wavlm.py        # main model: WavLM features, our classifier, its training
    config.py       # paths, sample rate, n_mels, seed, hyperparameters
    dataset.py      # parse filenames, build metadata, class weights
    training.py     # training helpers shared with legacy/
    evaluate.py     # accuracy, macro F1, confusion matrix, per-class report
  legacy/           # old from-scratch models, comparison only. src/ must not depend on it (evaluate.py loads it only to score the old runs)
    models.py       # CNN and CNN+LSTM
    train.py        # their training loop, early stopping, checkpointing
    features.py     # mel spectrogram, augmentation
    mel_dataset.py  # PyTorch Dataset of cached mel spectrograms
    notebooks/
  app/
    demo.py         # Gradio app with microphone input
  notebooks/
    eda.ipynb       # waveform and spectrogram plots, class balance
  outputs/
    checkpoints/
    figures/
    logs/
  report/
```

## Feature settings (legacy CNN models only)
- Sample rate 22050 Hz, mono.
- Trim silence, pad or crop to 3 seconds.
- Mel spectrogram: n_mels 128, n_fft 2048, hop_length 512, convert to dB.
- Normalize per spectrogram (mean 0, std 1).
- Compute once and cache to `data/processed/`. Do not recompute every epoch.
- Augmentation (train set only): add noise, pitch shift, time shift, SpecAugment masks.

## Models to compare
Main model (`src/wavlm.py`): audio at 16 kHz, trim silence, frozen WavLM Large, mean and std over time for each of the 24 layers, learned weighted average of the layers, 2 layer classifier. Only the classifier is trained. Features are cached in `data/processed/wavlm_large.npy`.

Comparison models (`legacy/`), trained from scratch on mel spectrograms. The first two share the same CNN front end: 4 conv blocks (Conv2d, BatchNorm, ReLU, MaxPool, Dropout). Blocks 1 and 2 pool freq and time, blocks 3 and 4 pool freq only, output (256, 8 freq, 32 time).
1. CNN + LSTM: average over freq, 32 time steps into a 2 layer BiLSTM, average over time, linear layer to 8 classes.
2. Plain CNN (ablation): global average pooling, linear layer. Shows what the LSTM adds.
3. RNN only (ablation): no CNN, a 2 layer BiLSTM reads the 130 mel frames directly. Answers the TA's question about RNNs and shows what the CNN front end adds.

## Training
- Loss: CrossEntropy with class weights (neutral has half the clips). Optimizer: AdamW, lr 1e-3, weight decay 1e-4.
- Scheduler: ReduceLROnPlateau on val loss.
- Early stopping, patience 10. Save best checkpoint by val macro F1.
- Fixed seed (42) for reproducibility.
- Log train/val loss and accuracy per epoch to `outputs/logs/` and plot curves.

## Evaluation
- Report test accuracy and macro F1.
- Confusion matrix figure saved to `outputs/figures/`.
- Compare CNN vs CNN+LSTM in one table.
- Note which emotions get confused (calm vs neutral is a known hard pair).

## Demo
- Gradio app: record from mic or upload a wav, show predicted emotion and class probabilities as a bar chart.
- Load the best checkpoint, apply the same feature pipeline as training.

## Milestones
1. Setup: venv, install requirements, confirm GPU, download and unzip data.
2. EDA: class counts, plot sample waveforms and spectrograms.
3. Features: build metadata.csv and cache spectrograms.
4. Baseline CNN: train, evaluate, save results.
5. CNN + LSTM: train, evaluate, compare.
6. Augmentation and tuning: measure gain over baseline.
7. Demo app.
8. Report and presentation: problem, data, method, results, limitations.

## Requirements
torch, torchaudio, librosa, numpy, pandas, scikit-learn, matplotlib, seaborn, tqdm, gradio, soundfile
