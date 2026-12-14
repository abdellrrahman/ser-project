"""Train one model on the cached mel spectrograms.

Usage:
    python -m src.train --model cnn_lstm              # full run
    python -m src.train --model cnn --epochs 3        # quick sanity run
    python -m src.train --model cnn_lstm --resume     # continue an interrupted run
    python -m src.train --model cnn_lstm --no-oversample --run-name cnn_lstm_cw  # class weights instead

Class imbalance: by default neutral is oversampled (balanced batches, unweighted
loss). --no-oversample switches to plain shuffling with a class-weighted loss.

Every epoch:
  - logs train/val loss, accuracy, val macro F1 to outputs/logs/<run>.csv
  - saves <run>_last.pt (model, optimizer, scheduler, epoch) so training can resume
  - saves <run>_best.pt when val macro F1 improves (this is the model to evaluate)
Stops early when val macro F1 has not improved for PATIENCE epochs.
"""
import argparse
import csv
import random
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

from . import config
from .dataset import SERDataset, class_weights, make_oversampler
from .models import build_model, count_params


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """One pass over loader. Trains if optimizer is given, otherwise only evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, preds, labels = 0.0, [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            preds.append(logits.argmax(1).cpu())
            labels.append(y.cpu())
    preds, labels = torch.cat(preds).numpy(), torch.cat(labels).numpy()
    return {
        "loss": total_loss / len(labels),
        "acc": float((preds == labels).mean()),
        "f1": float(f1_score(labels, preds, average="macro")),
    }


def save_history(history, path):
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def plot_history(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(ep, [h["train_loss"] for h in history], label="train")
    axes[0].plot(ep, [h["val_loss"] for h in history], label="val")
    axes[0].set(title="Loss", xlabel="epoch")
    axes[1].plot(ep, [h["train_acc"] for h in history], label="train acc")
    axes[1].plot(ep, [h["val_acc"] for h in history], label="val acc")
    axes[1].plot(ep, [h["val_f1"] for h in history], label="val macro F1")
    axes[1].set(title="Accuracy and F1", xlabel="epoch", ylim=(0, 1))
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def train(args):
    set_seed(config.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = args.run_name or args.model
    for d in (config.CHECKPOINT_DIR, config.LOG_DIR, config.FIGURE_DIR):
        d.mkdir(parents=True, exist_ok=True)
    last_path = config.CHECKPOINT_DIR / f"{run}_last.pt"
    best_path = config.CHECKPOINT_DIR / f"{run}_best.pt"

    train_ds = SERDataset("train", augment=not args.no_augment)
    oversample = not args.no_oversample
    if oversample:
        # Augmented oversampling: balanced batches, so the loss is left unweighted
        # (adding class weights on top would count neutral twice).
        train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                                  sampler=make_oversampler(train_ds.labels, config.SEED))
        weight = None
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        weight = class_weights().to(device)
    val_loader = DataLoader(SERDataset("val"), batch_size=64)

    model = build_model(args.model).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)

    start_epoch, best_f1, bad_epochs, history = 1, -1.0, 0, []
    if args.resume and last_path.exists():
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_f1, bad_epochs, history = ckpt["best_f1"], ckpt["bad_epochs"], ckpt["history"]
        print(f"Resumed {run} from epoch {ckpt['epoch']} (best val F1 {best_f1:.3f})")

    print(f"{run}: {args.model}, {count_params(model):,} params, device {device}, "
          f"train {len(train_loader.dataset)}, val {len(val_loader.dataset)}, "
          f"imbalance: {'oversampling' if oversample else 'class-weighted loss'}")

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, loss_fn, device, optimizer)
        va = run_epoch(model, val_loader, loss_fn, device)
        scheduler.step(va["loss"])
        lr = optimizer.param_groups[0]["lr"]

        improved = va["f1"] > best_f1
        if improved:
            best_f1, bad_epochs = va["f1"], 0
            torch.save({"model": model.state_dict(), "model_name": args.model,
                        "epoch": epoch, "val_f1": best_f1}, best_path)
        else:
            bad_epochs += 1

        history.append({"epoch": epoch, "train_loss": round(tr["loss"], 4), "train_acc": round(tr["acc"], 4),
                        "val_loss": round(va["loss"], 4), "val_acc": round(va["acc"], 4),
                        "val_f1": round(va["f1"], 4), "lr": lr, "seconds": round(time.time() - t0, 1)})
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "epoch": epoch, "best_f1": best_f1,
                    "bad_epochs": bad_epochs, "history": history, "model_name": args.model}, last_path)
        save_history(history, config.LOG_DIR / f"{run}.csv")

        print(f"epoch {epoch:3d} | train loss {tr['loss']:.3f} acc {tr['acc']:.3f} | "
              f"val loss {va['loss']:.3f} acc {va['acc']:.3f} F1 {va['f1']:.3f} | "
              f"lr {lr:.1e} | {time.time() - t0:.1f} s{'  *best' if improved else ''}")

        if bad_epochs >= config.PATIENCE:
            print(f"Early stopping: no val F1 gain for {config.PATIENCE} epochs")
            break

    plot_history(history, config.FIGURE_DIR / f"{run}_curves.png")
    print(f"Best val macro F1 {best_f1:.3f}, saved to {best_path}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["cnn", "cnn_lstm"], required=True)
    p.add_argument("--epochs", type=int, default=config.MAX_EPOCHS)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--lr", type=float, default=config.LR)
    p.add_argument("--no-augment", action="store_true", help="turn off time shift and SpecAugment")
    p.add_argument("--no-oversample", action="store_true",
                   help="use shuffling + class-weighted loss instead of oversampling neutral")
    p.add_argument("--resume", action="store_true", help="continue from <run>_last.pt")
    p.add_argument("--run-name", help="name for logs and checkpoints (default: model name)")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
