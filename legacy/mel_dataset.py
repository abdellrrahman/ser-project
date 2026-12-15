"""PyTorch Dataset of cached mel spectrograms, the input of the old CNN models."""
import numpy as np
import torch
from torch.utils.data import Dataset

from src import config
from src.dataset import load_metadata

from .features import spec_augment, time_shift


class SERDataset(Dataset):
    """Cached mel spectrograms for one split. Item: (tensor (1, 128, 130), label).

    augment=True applies time shift and SpecAugment on the fly (train set only).
    """

    def __init__(self, split, augment=False, seed=config.SEED):
        rows = load_metadata()
        idx = [i for i, r in enumerate(rows) if r["split"] == split]
        if not idx:
            raise ValueError(f"No rows for split {split!r}")
        self.mels = np.load(config.MELS_NPY)[idx]
        self.labels = np.array([int(rows[i]["emotion_id"]) for i in idx])
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        spec = self.mels[i]
        if self.augment:
            spec = spec_augment(time_shift(spec, self.rng), self.rng)
        x = torch.from_numpy(np.ascontiguousarray(spec)).unsqueeze(0)  # add channel dim
        return x, int(self.labels[i])
