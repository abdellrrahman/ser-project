"""CREMA-D: extra training clips for the WavLM classifier (7442 clips, 91 actors, 6 emotions).

Usage:
    python -m src.crema download   # about 600 MB into data/crema_d/ (safe to run again, skips finished files)
    python -m src.crema cache      # WavLM features for every clip (GPU, about 10 min)

Filename: actor_sentence_emotion_level.wav, for example 1001_DFA_ANG_XX.wav.
CREMA-D has no calm and no surprised, so those two classes still come from RAVDESS only.
The files come from the dataset's GitHub repo (Git LFS), which is why the URL says "media".
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen

import librosa
import numpy as np
import torch
from torch.utils.data import TensorDataset

from . import config
from .wavlm import DIM, LAYERS, SAMPLE_RATE, wave_to_features

REPO = "CheyneyComputerScience/CREMA-D"
TREE_URL = f"https://api.github.com/repos/{REPO}/git/trees/master?recursive=1"
MEDIA_URL = f"https://media.githubusercontent.com/media/{REPO}/master/AudioWAV/"
FEATURES_NPY = config.PROCESSED_DIR / "wavlm_crema.npy"  # row i matches clips()[i]
N_CLIPS = 7442
E = config.EMOTIONS
CODES = {"NEU": E.index("neutral"), "HAP": E.index("happy"), "SAD": E.index("sad"),
         "ANG": E.index("angry"), "FEA": E.index("fearful"), "DIS": E.index("disgust")}


def clips():
    """(path, emotion index, actor) for every downloaded clip, in a fixed (sorted) order."""
    out = []
    for f in sorted(config.CREMA_DIR.glob("*.wav")):
        actor, _, code, _ = f.stem.split("_")
        out.append((f, CODES[code], int(actor)))
    return out


def split_of(actor):
    return "test" if actor in config.CREMA_TEST_ACTORS else "val" if actor in config.CREMA_VAL_ACTORS else "train"


def download(workers=8):
    from tqdm import tqdm

    config.CREMA_DIR.mkdir(parents=True, exist_ok=True)
    tree = json.load(urlopen(TREE_URL, timeout=60))["tree"]
    names = sorted(t["path"].split("/")[1] for t in tree if t["path"].startswith("AudioWAV/") and t["path"].endswith(".wav"))
    if len(names) != N_CLIPS:
        raise ValueError(f"Expected {N_CLIPS} clips on GitHub, found {len(names)}")

    def get(name):
        out = config.CREMA_DIR / name
        if out.exists() and out.stat().st_size > 5000:
            return
        for attempt in range(3):
            data = urlopen(MEDIA_URL + name, timeout=60).read()
            if data[:4] == b"RIFF" and len(data) > 5000:  # a Git LFS pointer file is only 130 bytes
                out.write_bytes(data)
                return
            time.sleep(2)
        raise ValueError(f"{name}: got something that is not a wav file")

    with ThreadPoolExecutor(workers) as pool:
        list(tqdm(pool.map(get, names), total=len(names), desc="CREMA-D", mininterval=10))
    print(f"{len(clips())} clips in {config.CREMA_DIR}")


def cache_all():
    from tqdm import tqdm

    rows = clips()
    if len(rows) != N_CLIPS:
        raise ValueError(f"{len(rows)} clips in {config.CREMA_DIR}, expected {N_CLIPS}. Run the download step again.")
    X = np.lib.format.open_memmap(FEATURES_NPY, mode="w+", dtype=np.float32, shape=(len(rows), LAYERS, 2 * DIM))
    t0 = time.time()
    for i, (path, _, _) in enumerate(tqdm(rows, desc="WavLM features", mininterval=10)):
        y, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
        X[i] = wave_to_features(y, sr)
    X.flush()
    print(f"Saved {X.shape} to {FEATURES_NPY} in {time.time() - t0:.0f} s")


def load_split(split):
    """Cached CREMA-D features and labels for one split ('train', 'val' or 'test'), as a TensorDataset."""
    rows = clips()
    X = np.load(FEATURES_NPY, mmap_mode="r")
    if len(X) != len(rows):
        raise ValueError(f"{FEATURES_NPY} has {len(X)} rows but {len(rows)} clips are on disk. Run the cache step again.")
    idx = [i for i, (_, _, actor) in enumerate(rows) if split_of(actor) == split]
    return TensorDataset(torch.from_numpy(X[idx]), torch.tensor([rows[i][1] for i in idx]))


if __name__ == "__main__":
    steps = {"download": download, "cache": cache_all}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        sys.exit(__doc__)
    steps[sys.argv[1]]()
