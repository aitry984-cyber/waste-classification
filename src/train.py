"""Train one experiment and evaluate its best checkpoint on the held-out test set.

Example:
    python src/train.py --exp-name resnet18_finetune --model resnet18 --epochs 30
    python src/train.py --exp-name baseline_cnn --model baseline_cnn --lr 1e-3 --epochs 40

Outputs (results/<exp-name>/): config.json, history.csv, train.log,
training_curves.png, test_metrics.json, classification_report.txt,
confusion_matrix.png, misclassified.png, test_predictions.csv.
Checkpoint: models/<exp-name>.pt (best validation macro-F1).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

from data import DEFAULT_DATA_DIR, DEFAULT_SPLIT_DIR, build_loaders, class_weights
from evaluate import evaluate_checkpoint, plot_history
from models import build_model, count_parameters
from utils import CLASSES, PROJECT_ROOT, get_device, get_logger, save_json, set_seed


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train a waste classifier on TrashNet.")
    ap.add_argument("--exp-name", required=True, help="Name of the run (output folder).")
    ap.add_argument("--model", choices=["baseline_cnn", "resnet18"], default="resnet18")
    ap.add_argument("--no-pretrained", action="store_true",
                    help="ResNet-18 only: random init instead of ImageNet weights.")
    ap.add_argument("--freeze-backbone", action="store_true",
                    help="ResNet-18 only: train the final FC layer only (linear probe).")
    ap.add_argument("--no-augment", action="store_true", help="Disable train augmentation.")
    ap.add_argument("--no-class-weights", action="store_true",
                    help="Plain cross-entropy instead of inverse-frequency weights.")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--patience", type=int, default=10,
                    help="Early stopping patience on validation macro-F1 (0 = off).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--subset", type=int, default=None,
                    help="Use only N images per split (smoke test).")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    ap.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    ap.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "models")
    return ap.parse_args(argv)


def run_epoch(model, loader, criterion, device, optimizer=None):
    """One pass over ``loader``. Trains if an optimizer is given, else evaluates."""
    train = optimizer is not None
    model.train(train)
    total_loss, preds, targets = 0.0, [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            preds.append(logits.argmax(1).cpu())
            targets.append(y.cpu())
    preds, targets = torch.cat(preds).numpy(), torch.cat(targets).numpy()
    return (total_loss / len(loader.dataset), accuracy_score(targets, preds),
            f1_score(targets, preds, average="macro", zero_division=0))


def main(argv=None) -> dict:
    args = parse_args(argv)
    out_dir = args.results_dir / args.exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    args.models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.models_dir / f"{args.exp_name}.pt"
    log = get_logger("train", out_dir / "train.log")

    set_seed(args.seed)
    device = get_device(args.device)
    train_dl, val_dl, test_dl = build_loaders(
        args.data_dir, args.split_dir, args.img_size, args.batch_size,
        augment=not args.no_augment, num_workers=args.num_workers,
        subset=args.subset, seed=args.seed)

    model = build_model(args.model, len(CLASSES), pretrained=not args.no_pretrained,
                        freeze_backbone=args.freeze_backbone).to(device)
    n_total, n_train = count_parameters(model)

    weights = None
    if not args.no_class_weights:
        weights = class_weights(train_dl.dataset.targets).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)
    eval_criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(device=str(device), params_total=n_total, params_trainable=n_train,
                  train_size=len(train_dl.dataset), val_size=len(val_dl.dataset),
                  test_size=len(test_dl.dataset), torch_version=torch.__version__,
                  class_weights=None if weights is None else weights.cpu().tolist())
    save_json(config, out_dir / "config.json")
    log.info("Experiment %s | model=%s | device=%s | params=%s (trainable %s)",
             args.exp_name, args.model, device, f"{n_total:,}", f"{n_train:,}")
    log.info("Train/val/test sizes: %d/%d/%d", len(train_dl.dataset),
             len(val_dl.dataset), len(test_dl.dataset))

    history, best_f1, best_epoch, bad_epochs = [], -1.0, 0, 0
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc, tr_f1 = run_epoch(model, train_dl, criterion, device, optimizer)
        va_loss, va_acc, va_f1 = run_epoch(model, val_dl, eval_criterion, device)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        history.append(dict(epoch=epoch, lr=lr, train_loss=tr_loss, train_acc=tr_acc,
                            train_f1=tr_f1, val_loss=va_loss, val_acc=va_acc,
                            val_f1=va_f1, seconds=time.time() - t0))
        improved = va_f1 > best_f1
        if improved:
            best_f1, best_epoch, bad_epochs = va_f1, epoch, 0
            torch.save({"model_state": model.state_dict(), "model_name": args.model,
                        "classes": CLASSES, "img_size": args.img_size, "epoch": epoch,
                        "val_f1": va_f1, "config": config}, ckpt_path)
        else:
            bad_epochs += 1
        log.info("Ep %02d/%d | train loss %.3f acc %.3f | val loss %.3f acc %.3f F1 %.3f "
                 "| lr %.1e | %.0fs%s", epoch, args.epochs, tr_loss, tr_acc, va_loss,
                 va_acc, va_f1, lr, time.time() - t0, "  *best*" if improved else "")
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        if args.patience and bad_epochs >= args.patience:
            log.info("Early stopping: no val F1 improvement for %d epochs.", args.patience)
            break

    train_minutes = (time.time() - t_start) / 60
    log.info("Training finished in %.1f min. Best val macro-F1 %.4f at epoch %d.",
             train_minutes, best_f1, best_epoch)
    plot_history(pd.DataFrame(history), out_dir / "training_curves.png", args.exp_name)

    metrics = evaluate_checkpoint(ckpt_path, test_dl, device, out_dir)
    metrics.update(exp_name=args.exp_name, best_epoch=best_epoch, best_val_f1=best_f1,
                   epochs_run=len(history), train_minutes=round(train_minutes, 2),
                   params_trainable=n_train)
    save_json(metrics, out_dir / "test_metrics.json")
    log.info("TEST | acc %.4f | macro-P %.4f | macro-R %.4f | macro-F1 %.4f",
             metrics["accuracy"], metrics["macro_precision"], metrics["macro_recall"],
             metrics["macro_f1"])
    return metrics


if __name__ == "__main__":
    main()
