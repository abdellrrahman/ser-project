"""Parse RAVDESS filenames and build metadata.csv with an actor-based split.

Filename pattern: modality-channel-emotion-intensity-statement-repetition-actor.wav
Example: 03-01-05-02-01-01-12.wav is speech, angry, strong intensity, actor 12 (female).
"""
import csv
from pathlib import Path

import numpy as np
import torch

try:
    from . import config
except ImportError:  # allows `python src/dataset.py`
    import config


def parse_filename(path):
    """Turn one RAVDESS filename into a dict of labels."""
    parts = Path(path).stem.split("-")
    if len(parts) != 7:
        raise ValueError(f"Unexpected filename: {path}")
    modality, channel, emotion, intensity, statement, repetition, actor = map(int, parts)
    return {
        "path": str(path),
        "emotion_id": emotion - 1,  # 0-based class index
        "emotion": config.EMOTIONS[emotion - 1],
        "intensity": "normal" if intensity == 1 else "strong",
        "statement": statement,
        "repetition": repetition,
        "actor": actor,
        "gender": "male" if actor % 2 == 1 else "female",
    }


def split_for_actor(actor):
    if actor in config.TRAIN_ACTORS:
        return "train"
    if actor in config.VAL_ACTORS:
        return "val"
    if actor in config.TEST_ACTORS:
        return "test"
    raise ValueError(f"Actor {actor} is not in any split")


def build_metadata(raw_dir=config.RAW_DIR, out_csv=config.METADATA_CSV):
    """Scan raw_dir for wav files and write one row per file to out_csv."""
    files = sorted(Path(raw_dir).rglob("*.wav"))
    rows = []
    for f in files:
        row = parse_filename(f.relative_to(config.ROOT))
        row["split"] = split_for_actor(row["actor"])
        rows.append(row)
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def load_metadata(csv_path=config.METADATA_CSV):
    with open(csv_path, newline="") as fh:
        return list(csv.DictReader(fh))


def weights_from_labels(labels):
    """Inverse frequency weights for CrossEntropyLoss, mean 1. Rare classes get a larger weight."""
    counts = np.bincount(labels, minlength=config.NUM_CLASSES)
    w = counts.sum() / (config.NUM_CLASSES * counts)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def class_weights(split="train"):
    """Weights for one split of RAVDESS. Neutral gets about 2x."""
    return weights_from_labels([int(r["emotion_id"]) for r in load_metadata() if r["split"] == split])


if __name__ == "__main__":
    from collections import Counter

    rows = build_metadata()
    print(f"Wrote {len(rows)} rows to {config.METADATA_CSV}")
    print("Per split:", dict(Counter(r["split"] for r in rows)))
    print("Per emotion:", dict(Counter(r["emotion"] for r in rows)))
