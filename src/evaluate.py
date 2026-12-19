"""Evaluate trained models: accuracy, macro F1, per-class report, confusion matrix.

Usage:
    python -m src.evaluate --runs wavlm cnn_lstm cnn                 # val split (default)
    python -m src.evaluate --runs wavlm cnn_lstm cnn --split test    # final numbers, run once

Loads outputs/checkpoints/<run>_best.pt for each run, predicts the chosen split,
prints a comparison table, the per-class recall and the most confused emotion pairs,
and saves one confusion matrix per run to outputs/figures/.

Use the val split while tuning. The test split (actors 22 to 24) is for the final
report only, so look at it once.
"""
import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader

from . import config
from .wavlm import WavLMHead, load_split


def predict(run, split="val", device=None):
    """Load <run>_best.pt and return (true labels, predicted labels) for the split."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    path = config.CHECKPOINT_DIR / f"{run}_best.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Train it first, see the Run section of README.md")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt["model_name"] == "wavlm":  # our classifier on cached WavLM features
        model, data = WavLMHead(), load_split(split)
    else:                              # old CNN models on cached mel spectrograms
        from legacy.mel_dataset import SERDataset
        from legacy.models import build_model
        model, data = build_model(ckpt["model_name"]), SERDataset(split)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    loader = DataLoader(data, batch_size=64)
    preds, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            preds.append(model(x.to(device)).argmax(1).cpu())
            labels.append(y)
    return torch.cat(labels).numpy(), torch.cat(preds).numpy(), ckpt


def per_class_table(y_true, y_pred):
    """One row per emotion: precision, recall, F1 and number of clips."""
    ids = list(range(config.NUM_CLASSES))
    p, r, f, n = precision_recall_fscore_support(y_true, y_pred, labels=ids, zero_division=0)
    return pd.DataFrame({"precision": p, "recall": r, "f1": f, "clips": n}, index=config.EMOTIONS).round(3)


def top_confusions(cm, k=5):
    """The k most frequent mistakes as (true emotion, predicted emotion, count)."""
    off = cm.copy()
    np.fill_diagonal(off, 0)
    order = np.argsort(off, axis=None)[::-1][:k]
    out = []
    for flat in order:
        t, p = np.unravel_index(flat, off.shape)
        if off[t, p] > 0:
            out.append((config.EMOTIONS[t], config.EMOTIONS[p], int(off[t, p])))
    return out


def plot_confusion(cm, title, path=None):
    """Confusion matrix with counts in each cell, colored by the share of the true class."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    share = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(share, annot=cm, fmt="d", cmap="Blues", vmin=0, vmax=1, cbar_kws={"label": "share of true class"},
                xticklabels=config.EMOTIONS, yticklabels=config.EMOTIONS, ax=ax)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.tight_layout()
    if path is not None:
        config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130)
    return fig


def evaluate_run(run, split="val", device=None):
    """Everything for one run: metrics, per-class table, confusion matrix, top mistakes."""
    y_true, y_pred, ckpt = predict(run, split, device)
    ids = list(range(config.NUM_CLASSES))
    cm = confusion_matrix(y_true, y_pred, labels=ids)
    return {
        "run": run, "model": ckpt["model_name"], "epoch": ckpt["epoch"], "split": split,
        "acc": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, average="macro"),
        "per_class": per_class_table(y_true, y_pred),
        "cm": cm,
        "confusions": top_confusions(cm),
    }


def comparison_table(results):
    """One row per run: the table for the report."""
    return pd.DataFrame(
        [{"run": r["run"], "model": r["model"], "best epoch": r["epoch"],
          "accuracy": round(r["acc"], 3), "macro F1": round(r["f1"], 3)} for r in results]
    ).set_index("run")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=["wavlm", "cnn_lstm", "cnn"], help="run names (checkpoint prefixes)")
    p.add_argument("--split", choices=["val", "test"], default="val")
    args = p.parse_args()
    if args.split == "test":
        print("NOTE: test split. Use these numbers for the final report only.\n")

    results = [evaluate_run(run, args.split) for run in args.runs]
    for r in results:
        print(f"=== {r['run']} ({r['model']}, best epoch {r['epoch']}) on {r['split']} ===")
        print(r["per_class"].to_string())
        print("Most confused:", "; ".join(f"{t} as {p} x{n}" for t, p, n in r["confusions"]), "\n")
        fig = plot_confusion(r["cm"], f"{r['run']} ({r['split']}): acc {r['acc']:.3f}, macro F1 {r['f1']:.3f}",
                             config.FIGURE_DIR / f"{r['run']}_{r['split']}_confusion.png")
        plt.close(fig)

    table = comparison_table(results)
    print(table.to_string())
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.LOG_DIR / f"results_{args.split}.csv")
    print(f"\nSaved confusion matrices to {config.FIGURE_DIR} and the table to {config.LOG_DIR / f'results_{args.split}.csv'}")


if __name__ == "__main__":
    main()
