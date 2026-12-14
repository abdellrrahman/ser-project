# Speech Emotion Recognition (EED475 Project 11)

Classify the emotion in a speech clip with deep learning. The input is a mel spectrogram of the audio, the models are a CNN+LSTM (main model) and a plain CNN (ablation), and the dataset is RAVDESS (24 actors, 8 emotions).

Emotions: neutral, calm, happy, sad, angry, fearful, disgust, surprised.

## Status

| Part | State |
|---|---|
| Setup, EDA, features and cache | Done |
| Dataset class, CNN and CNN+LSTM models, training script | Done, only short test runs so far |
| `evaluate.py` and `evaluate.ipynb` (accuracy, macro F1, per-class report, confusion matrix) | Done |
| Full training runs on the final settings, results table | Next |
| Gradio demo (`app/demo.py`) | Not started |

See `report/progress_report_2.pdf` for the full status.

## How it works

1. Each wav is loaded at 22050 Hz mono, silence is trimmed, and it is padded or cropped to 3 s.
2. It becomes a 128 band mel spectrogram in dB, normalized per clip. Shape `(128, 130)`.
3. All 1440 spectrograms are cached once in `data/processed/mels.npy`.
4. A CNN reads the spectrogram. For the main model a 2 layer BiLSTM then reads the CNN output over time. The plain CNN averages instead, so comparing the two shows what the LSTM adds.
5. Split by actor, never by file, so the test set only has unseen voices: train actors 1 to 18, val 19 to 21, test 22 to 24.

## Setup

Python 3.11. Use one virtual environment per operating system (`.venv` on Linux and macOS, `.venv-win` on Windows). Details and extra notes are in `SETUP.md`.

```
git clone https://github.com/abdellrrahman/ser-project.git
cd ser-project
uv venv --python 3.11 .venv-win          # Windows. On Linux use .venv
.venv-win\Scripts\activate               # Linux: source .venv/bin/activate
```

Install PyTorch first, from the CUDA index. A plain `pip install -r requirements.txt` would give a CPU only build.

```
uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
uv pip install librosa numpy pandas scikit-learn matplotlib seaborn tqdm gradio soundfile ipykernel
```

No GPU? Training still runs on the CPU, only much slower. Use Colab or Kaggle with the same files instead.

Check the GPU:

```
python -c "import torch; print(torch.cuda.is_available())"
```

## Data

`data/` is not in git. There are two ways to get it.

**Option A, fast (enough to train).** Ask a teammate for `mels.npy` and `metadata.csv` (shared on Google Drive) and put both in `data/processed/`.

**Option B, from scratch.**
1. Download `Audio_Speech_Actors_01-24.zip` from https://zenodo.org/records/1188976 and unzip it into `data/raw/` so you have `data/raw/Actor_01` to `data/raw/Actor_24`.
2. Build the metadata: `python src/dataset.py`
3. Build the cache (about 25 s): `python src/features.py`

## Run

Run these from the project folder, with the environment activated.

```
python -m src.train --model cnn --epochs 3           # quick sanity run, under a minute
python -m src.train --model cnn_lstm                 # full run of the main model
python -m src.train --model cnn                      # full run of the ablation
python -m src.train --model cnn_lstm --resume        # continue an interrupted run
python -m src.evaluate --runs cnn_lstm cnn           # val split: table, per-class recall, confusion matrices
python -m src.evaluate --runs cnn_lstm cnn --split test   # final numbers, run once at the end
```

Useful flags: `--epochs`, `--batch-size`, `--lr`, `--no-augment`, `--run-name`.

Each run writes:
- `outputs/checkpoints/<run>_last.pt`: saved every epoch, used by `--resume`
- `outputs/checkpoints/<run>_best.pt`: best validation macro F1, the model to evaluate
- `outputs/logs/<run>.csv`: loss, accuracy and F1 per epoch
- `outputs/figures/<run>_curves.png`: training curves

A full run takes about 5 to 9 minutes on a GTX 1650 and uses about 0.5 GB of VRAM. Training stops early after 10 epochs without a validation macro F1 gain.

## Project layout

```
src/
  config.py      paths, labels, actor split, audio and training settings
  dataset.py     filename parser, metadata.csv, SERDataset, class weights
  features.py    audio to mel spectrogram, augmentation, caching
  models.py      CNN and CNN+LSTM
  train.py       training loop, early stopping, checkpoints, logs
  evaluate.py    accuracy, macro F1, per-class report, confusion matrix
app/
  demo.py        (planned) Gradio demo with microphone input
notebooks/
  eda.ipynb      class balance, durations, waveforms, spectrograms
outputs/         checkpoints (not in git), logs, figures
report/          proposal and progress reports
```

## Known issues

- **cuDNN LSTM crash on Windows.** With torch 2.14.1+cu126 on a GTX 1650, any process that ran the LSTM through cuDNN exited with status `C0000409` after finishing. `models.py` turns cuDNN off for the LSTM layer only, so the exit code is clean. Costs a few seconds per epoch.
- **Windows paths.** `metadata.csv` stores paths relative to the project root. Rebuilding it on Windows can write backslashes, which break on Linux. Share one copy instead of rebuilding it on each machine.

## Team workflow

- Work on your own branch, open a small pull request into `main`, merge only when the code runs.
- `data/` and `outputs/checkpoints/` stay out of git. Share them through Google Drive.
- Fixed seed 42. Only one person runs the final training so the results table has one set of numbers.
