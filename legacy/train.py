"""Train one of the old models (CNN, CNN+LSTM or RNN) on the cached mel spectrograms.

Usage:
    python -m legacy.train --model cnn_lstm              # full run
    python -m legacy.train --model cnn --epochs 3        # quick sanity run
    python -m legacy.train --model cnn_lstm --resume     # continue an interrupted run
    python -m legacy.train --model rnn --crema           # RAVDESS + CREMA-D train clips, saved as rnn_crema

Every epoch:
  - logs train/val loss, accuracy, val macro F1 to outputs/logs/<run>.csv
  - saves <run>_last.pt (model, optimizer, scheduler, epoch) so training can resume
  - saves <run>_best.pt when val macro F1 improves (this is the model to evaluate)
Stops early when val macro F1 has not improved for PATIENCE epochs.
"""
import argparse
import time

import torch
from torch import nn
from torch.utils.data import DataLoader

from src import config
from src.dataset import weights_from_labels
from src.training import count_params, plot_history, run_epoch, save_history, set_seed

from .mel_dataset import SERDataset
from .models import MODELS, build_model


def train(args):
    set_seed(config.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = args.run_name or (f"{args.model}_crema" if args.crema else args.model)
    for d in (config.CHECKPOINT_DIR, config.LOG_DIR, config.FIGURE_DIR):
        d.mkdir(parents=True, exist_ok=True)
    last_path = config.CHECKPOINT_DIR / f"{run}_last.pt"
    best_path = config.CHECKPOINT_DIR / f"{run}_best.pt"

    train_set = SERDataset("train", augment=not args.no_augment,
                           sources=("ravdess", "crema") if args.crema else ("ravdess",))
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(SERDataset("val"), batch_size=64)  # val stays RAVDESS, so runs compare with each other

    model = build_model(args.model).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights_from_labels(train_set.labels).to(device))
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
          f"train {len(train_loader.dataset)}, val {len(val_loader.dataset)}")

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
    p.add_argument("--model", choices=list(MODELS), required=True)
    p.add_argument("--epochs", type=int, default=config.MAX_EPOCHS)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--lr", type=float, default=config.LR)
    p.add_argument("--crema", action="store_true", help="also train on CREMA-D (python -m legacy.features crema first)")
    p.add_argument("--no-augment", action="store_true", help="turn off time shift and SpecAugment")
    p.add_argument("--resume", action="store_true", help="continue from <run>_last.pt")
    p.add_argument("--run-name", help="name for logs and checkpoints (default: model name)")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
