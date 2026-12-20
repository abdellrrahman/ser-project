"""Main model: frozen WavLM Large (pretrained by Microsoft) + our own small classifier.

audio -> WavLM (already trained, never changed) -> features -> classifier (we train this) -> emotion

Usage:
    python -m src.wavlm cache                 # once: turn all 1440 clips into features (GPU, about 2 min)
    python -m src.wavlm train                 # train the classifier on the cached features (seconds)
    python -m src.wavlm train --crema --run-name wavlm_crema   # same, with CREMA-D clips added to train
    python -m src.evaluate --runs wavlm       # score it on the val split

WavLM is frozen, so a clip always gives the same features. That is why we compute
them once and save them. Training takes seconds, so there is no --resume here.
"""
import argparse
import time
from functools import lru_cache

import librosa
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from . import config
from .dataset import load_metadata, weights_from_labels
from .training import count_params, plot_history, run_epoch, save_history, set_seed

SAMPLE_RATE = 16000  # WavLM was trained on 16 kHz audio
LAYERS, DIM = 24, 1024
FEATURES_NPY = config.PROCESSED_DIR / "wavlm_large.npy"  # row i matches row i of metadata.csv
HEAD_WEIGHT_DECAY = 1e-2


# ---------- Step 1: audio to features ----------

@lru_cache(maxsize=1)
def load_encoder(device):
    """The pretrained WavLM Large model (1.2 GB download the first time)."""
    import torchaudio
    return torchaudio.pipelines.WAVLM_LARGE.get_model().eval().to(device)


def wave_to_features(y, sr, device=None):
    """Mono waveform to features, shape (24 layers, 2048). Use this in the demo too.

    Each WavLM layer gives 1024 numbers per 20 ms. We keep the mean and the std over
    time, so clips of any length give the same shape.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
    trimmed, _ = librosa.effects.trim(y, top_db=config.TRIM_TOP_DB)
    y = trimmed if len(trimmed) else y
    wave = torch.from_numpy(np.array(y, dtype=np.float32))[None].to(device)
    # Keep 32-bit floats: 16-bit autocast turned every feature into NaN on the GTX 1650.
    with torch.inference_mode():
        layers, _ = load_encoder(device).extract_features(wave)
        h = torch.stack([layer[0] for layer in layers])  # (24, time, 1024)
        feats = torch.cat([h.mean(1), h.std(1)], dim=-1).cpu().numpy()
    if not np.isfinite(feats).all():
        raise ValueError("WavLM features contain NaN or inf")
    return feats


def cache_all():
    from tqdm import tqdm

    rows = load_metadata()
    X = np.zeros((len(rows), LAYERS, 2 * DIM), dtype=np.float32)
    t0 = time.time()
    for i, r in enumerate(tqdm(rows, desc="WavLM features", mininterval=10)):
        y, sr = librosa.load(config.ROOT / r["path"].replace("\\", "/"), sr=SAMPLE_RATE, mono=True)
        X[i] = wave_to_features(y, sr)
    np.save(FEATURES_NPY, X)
    print(f"Saved {X.shape} to {FEATURES_NPY} ({FEATURES_NPY.stat().st_size / 1e6:.0f} MB) in {time.time() - t0:.0f} s")


def load_split(split):
    """Cached features and labels for one split, as a TensorDataset."""
    rows = load_metadata()
    idx = [i for i, r in enumerate(rows) if r["split"] == split]
    X = np.load(FEATURES_NPY, mmap_mode="r")
    if len(X) != len(rows):
        raise ValueError(f"{FEATURES_NPY} has {len(X)} rows but metadata.csv has {len(rows)}. Run the cache step again.")
    return TensorDataset(torch.from_numpy(X[idx]), torch.tensor([int(rows[i]["emotion_id"]) for i in idx]))


# ---------- Step 2: our classifier ----------

class WavLMHead(nn.Module):
    """Learned weighted average of the 24 WavLM layers, then a small 2 layer network.

    mean and std come from the train split only and are saved inside the checkpoint,
    so evaluate.py and the demo scale their inputs exactly like training did.
    """

    def __init__(self, num_classes=config.NUM_CLASSES, hidden=128, dropout=0.3):
        super().__init__()
        self.register_buffer("mean", torch.zeros(LAYERS, 2 * DIM))
        self.register_buffer("std", torch.ones(LAYERS, 2 * DIM))
        self.layer_weights = nn.Parameter(torch.zeros(LAYERS))  # softmax of zeros = plain average
        self.net = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(2 * DIM, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, num_classes),
        )

    def fit_scaler(self, X):
        self.mean.copy_(X.mean(0))
        self.std.copy_(X.std(0) + 1e-5)

    def forward(self, x):                                        # (B, 24, 2048)
        x = (x - self.mean) / self.std
        w = self.layer_weights.softmax(0)
        return self.net((x * w[None, :, None]).sum(1))           # logits (B, num_classes)


def train(args):
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for d in (config.CHECKPOINT_DIR, config.LOG_DIR, config.FIGURE_DIR):
        d.mkdir(parents=True, exist_ok=True)
    best_path = config.CHECKPOINT_DIR / f"{args.run_name}_best.pt"

    train_set, val_set = load_split("train"), load_split("val")  # val stays RAVDESS, so runs compare with each other
    if args.crema:  # extra training clips only, see src/crema.py
        from .crema import load_split as load_crema
        extra = load_crema("train")
        train_set = TensorDataset(torch.cat([train_set.tensors[0], extra.tensors[0]]),
                                  torch.cat([train_set.tensors[1], extra.tensors[1]]))
    model = WavLMHead().to(device)
    model.fit_scaler(train_set.tensors[0])  # train clips only, never val or test
    train_loader = DataLoader(train_set, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=64)
    loss_fn = nn.CrossEntropyLoss(weight=weights_from_labels(train_set.tensors[1].numpy()).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_decay=HEAD_WEIGHT_DECAY)
    print(f"{args.run_name}: {count_params(model):,} trainable params, train {len(train_set)}, val {len(val_set)}")

    best_f1, bad_epochs, history = -1.0, 0, []
    for epoch in range(1, config.MAX_EPOCHS + 1):
        tr = run_epoch(model, train_loader, loss_fn, device, optimizer)
        va = run_epoch(model, val_loader, loss_fn, device)
        improved = va["f1"] > best_f1
        if improved:
            best_f1, bad_epochs = va["f1"], 0
            torch.save({"model": model.state_dict(), "model_name": "wavlm", "encoder": "WAVLM_LARGE",
                        "epoch": epoch, "val_f1": best_f1}, best_path)
        else:
            bad_epochs += 1
        history.append({"epoch": epoch, "train_loss": round(tr["loss"], 4), "train_acc": round(tr["acc"], 4),
                        "val_loss": round(va["loss"], 4), "val_acc": round(va["acc"], 4), "val_f1": round(va["f1"], 4)})
        print(f"epoch {epoch:3d} | train loss {tr['loss']:.3f} acc {tr['acc']:.3f} | "
              f"val loss {va['loss']:.3f} acc {va['acc']:.3f} F1 {va['f1']:.3f}{'  *best' if improved else ''}")
        if bad_epochs >= config.PATIENCE:
            print(f"Early stopping: no val F1 gain for {config.PATIENCE} epochs")
            break
    save_history(history, config.LOG_DIR / f"{args.run_name}.csv")
    plot_history(history, config.FIGURE_DIR / f"{args.run_name}_curves.png")
    print(f"Best val macro F1 {best_f1:.3f}, saved to {best_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["cache", "train"])
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--run-name", default="wavlm")
    p.add_argument("--crema", action="store_true", help="also train on the CREMA-D clips (python -m src.crema first)")
    args = p.parse_args()
    cache_all() if args.step == "cache" else train(args)
