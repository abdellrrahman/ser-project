# Speech Emotion Recognition (EED475 Project 11)

Classify the emotion in a speech clip with deep learning. The main model is WavLM Large (pretrained by Microsoft, kept frozen) with our own small classifier on top. A CNN+LSTM and a plain CNN trained from scratch are the comparison. The dataset is RAVDESS (24 actors, 8 emotions).

Emotions: neutral, calm, happy, sad, angry, fearful, disgust, surprised.

## Status

| Part | State |
|---|---|
| Setup, EDA, features and cache | Done |
| Old models: CNN and CNN+LSTM trained from scratch (`legacy/`) | Done |
| Main model: frozen WavLM Large + our classifier (`src/wavlm.py`) | Done |
| `evaluate.py` and `evaluate.ipynb` (accuracy, macro F1, per-class report, confusion matrix) | Done |
| Final scores on the test split | Next, run once at the end |
| Gradio demo (`app/demo.py`) | Not started |

Validation results (actors 19 to 21, seed 42, not the final test scores):

| Model | Accuracy | Macro F1 |
|---|---|---|
| WavLM Large + our classifier | 0.778 | 0.788 |
| Plain CNN from scratch | 0.550 | 0.524 |
| CNN+LSTM from scratch | 0.517 | 0.482 |

`report/progress_report_2.pdf` describes the project before the switch to WavLM.

## How it works

Main model: each wav is loaded at 16 kHz and trimmed, WavLM turns it into features (cached once in `data/processed/wavlm_large.npy`), and our classifier predicts the emotion from them.

Comparison models (code in `legacy/`):

1. Each wav is loaded at 22050 Hz mono, silence is trimmed, and it is padded or cropped to 3 s.
2. It becomes a 128 band mel spectrogram in dB, normalized per clip. Shape `(128, 130)`.
3. All 1440 spectrograms are cached once in `data/processed/mels.npy`.
4. A CNN reads the spectrogram. For the CNN+LSTM a 2 layer BiLSTM then reads the CNN output over time. The plain CNN averages instead, so comparing the two shows what the LSTM adds.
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

The main model also needs `wavlm_large.npy` (283 MB) in the same folder. Ask for it too, or build it from the raw audio with `python -m src.wavlm cache`.

**Option B, from scratch.**
1. Download `Audio_Speech_Actors_01-24.zip` from https://zenodo.org/records/1188976 and unzip it into `data/raw/` so you have `data/raw/Actor_01` to `data/raw/Actor_24`.
2. Build the metadata: `python src/dataset.py`
3. Build the mel spectrogram cache for the old CNN models (about 25 s): `python -m legacy.features`

## Run

Run these from the project folder, with the environment activated.

```
python -m src.wavlm cache                            # once: WavLM features for all clips (about 2 min, 1.2 GB download the first time)
python -m src.wavlm train                            # main model: train our classifier (seconds)
python -m legacy.train --model cnn --epochs 3        # quick sanity run, under a minute
python -m legacy.train --model cnn_lstm              # full run of the CNN+LSTM
python -m legacy.train --model cnn                   # full run of the plain CNN
python -m legacy.train --model rnn                   # full run of the RNN only (BiLSTM on mel frames, no CNN)
python -m legacy.features crema                      # once: mel spectrograms of CREMA-D (after python -m src.crema download)
python -m legacy.train --model cnn_lstm --crema      # same models with CREMA-D added to train, saved as <model>_crema
python -m legacy.train --model cnn_lstm --resume     # continue an interrupted run
python -m src.evaluate --runs wavlm cnn_lstm cnn rnn     # val split: table, per-class recall, confusion matrices
python -m src.evaluate --runs wavlm cnn_lstm cnn rnn --split test   # final numbers, run once at the end
```

Useful flags for `legacy.train`: `--epochs`, `--batch-size`, `--lr`, `--no-augment`, `--run-name`.

Each run writes:
- `outputs/checkpoints/<run>_last.pt`: saved every epoch, used by `--resume`
- `outputs/checkpoints/<run>_best.pt`: best validation macro F1, the model to evaluate
- `outputs/logs/<run>.csv`: loss, accuracy and F1 per epoch
- `outputs/figures/<run>_curves.png`: training curves

A full run takes about 5 to 9 minutes on a GTX 1650 and uses about 0.5 GB of VRAM. Training stops early after 10 epochs without a validation macro F1 gain.

## Project layout

```
src/
  wavlm.py       main model: WavLM features, our classifier, its training
  config.py      paths, labels, actor split, audio and training settings
  dataset.py     filename parser, metadata.csv, class weights
  training.py    training helpers shared with legacy/
  evaluate.py    accuracy, macro F1, per-class report, confusion matrix
legacy/          old models, kept only as the comparison
  models.py      CNN and CNN+LSTM
  train.py       their training loop, early stopping, checkpoints, logs
  features.py    audio to mel spectrogram, augmentation, caching
  mel_dataset.py SERDataset (cached mel spectrograms)
  notebooks/     models, features and Colab training notebooks
app/
  demo.py        (planned) Gradio demo with microphone input
notebooks/
  config.ipynb, dataset.ipynb, eda.ipynb, evaluate.ipynb
outputs/         checkpoints (not in git), logs, figures
report/          proposal and progress reports
```

## Known issues

- **cuDNN LSTM crash on Windows.** With torch 2.14.1+cu126 on a GTX 1650, any process that ran the LSTM through cuDNN exited with status `C0000409` after finishing. `legacy/models.py` turns cuDNN off for the LSTM layer only, so the exit code is clean. Costs a few seconds per epoch.
- **Windows paths.** `metadata.csv` stores paths relative to the project root. Rebuilding it on Windows can write backslashes, which break on Linux. Share one copy instead of rebuilding it on each machine.

## Team workflow

- Work on your own branch, open a small pull request into `main`, merge only when the code runs.
- `data/` and `outputs/checkpoints/` stay out of git. Share them through Google Drive.
- Fixed seed 42. Only one person runs the final training so the results table has one set of numbers.
