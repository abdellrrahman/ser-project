"""PyTorch Dataset of cached mel spectrograms, the input of the old CNN models."""
import numpy as np
import torch
from torch.utils.data import Dataset

from src import config
from src.dataset import load_metadata

from .features import CREMA_MELS_NPY, spec_augment, time_shift


class SERDataset(Dataset):
    """Cached mel spectrograms for one split. Item: (tensor (1, 128, 130), label).

    augment=True applies time shift and SpecAugment on the fly (train set only).
    sources: ("ravdess",) by default, ("ravdess", "crema") to add CREMA-D clips, ("crema",) for CREMA-D alone.
    """

    def __init__(self, split, augment=False, seed=config.SEED, sources=("ravdess",)):
        mels, labels = [], []
        if "ravdess" in sources:
            rows = load_metadata()
            idx = [i for i, r in enumerate(rows) if r["split"] == split]
            mels.append(np.load(config.MELS_NPY)[idx])
            labels.append([int(rows[i]["emotion_id"]) for i in idx])
        if "crema" in sources:
            from src import crema  # legacy may import src, never the other way round

            rows = crema.clips()
            idx = [i for i, (_, _, actor) in enumerate(rows) if crema.split_of(actor) == split]
            all_mels = np.load(CREMA_MELS_NPY)
            if len(all_mels) != len(rows):
                raise ValueError(f"{CREMA_MELS_NPY} has {len(all_mels)} rows but {len(rows)} clips are on disk. "
                                 "Run python -m legacy.features crema again")
            mels.append(all_mels[idx])
            labels.append([rows[i][1] for i in idx])
        if not sum(len(l) for l in labels):
            raise ValueError(f"No rows for split {split!r}")
        self.mels = np.concatenate(mels)
        self.labels = np.concatenate(labels).astype(int)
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
