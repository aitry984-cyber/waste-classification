"""Evaluate a saved checkpoint on the test split and produce plots.

Example:
    python src/evaluate.py --checkpoint models/resnet18_finetune.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report,  # noqa: E402
                             confusion_matrix, precision_recall_fscore_support)

from data import (DEFAULT_DATA_DIR, DEFAULT_SPLIT_DIR, IMAGENET_MEAN,  # noqa: E402
                  IMAGENET_STD, build_loaders)
from models import build_model  # noqa: E402
from utils import CLASSES, PROJECT_ROOT, get_device, save_json  # noqa: E402


def load_checkpoint(path: Path, device: torch.device):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}. Train a model first.")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model_name"], len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), ckpt


@torch.no_grad()
def predict_loader(model, loader, device):
    probs, targets = [], []
    for x, y in loader:
        probs.append(torch.softmax(model(x.to(device)), 1).cpu())
        targets.append(y)
    return torch.cat(probs).numpy(), torch.cat(targets).numpy()


def plot_confusion(cm: np.ndarray, path: Path, title: str) -> None:
    cm_norm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cm[i, j]}\n{cm_norm[i, j]:.0%}", ha="center", va="center",
                    fontsize=8, color="white" if cm_norm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history(hist: pd.DataFrame, path: Path, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(hist.epoch, hist.train_loss, label="train")
    axes[0].plot(hist.epoch, hist.val_loss, label="validation")
    axes[0].set_title("Loss")
    axes[1].plot(hist.epoch, hist.train_acc, label="train acc")
    axes[1].plot(hist.epoch, hist.val_acc, label="val acc")
    axes[1].plot(hist.epoch, hist.val_f1, "--", label="val macro-F1")
    axes[1].set_title("Accuracy / F1")
    axes[1].set_ylim(0, 1)
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_misclassified(loader, probs, targets, path: Path, n: int = 12) -> None:
    """Grid of the most confidently wrong test predictions (failure cases)."""
    preds = probs.argmax(1)
    wrong = np.where(preds != targets)[0]
    if len(wrong) == 0:
        return
    wrong = wrong[np.argsort(-probs[wrong, preds[wrong]])][:n]
    cols = 4
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.4))
    mean, std = np.array(IMAGENET_MEAN), np.array(IMAGENET_STD)
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, i in zip(np.atleast_1d(axes).ravel(), wrong):
        img = loader.dataset[i][0].permute(1, 2, 0).numpy() * std + mean
        ax.imshow(np.clip(img, 0, 1))
        ax.set_title(f"true: {CLASSES[targets[i]]}\npred: {CLASSES[preds[i]]} "
                     f"({probs[i, preds[i]]:.0%})", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def compute_metrics(probs: np.ndarray, targets: np.ndarray) -> dict:
    preds = probs.argmax(1)
    p, r, f, s = precision_recall_fscore_support(targets, preds, labels=range(len(CLASSES)),
                                                 zero_division=0)
    return {
        "accuracy": float(accuracy_score(targets, preds)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]),
                          "f1": float(f[i]), "support": int(s[i])}
                      for i, c in enumerate(CLASSES)},
        "confusion_matrix": confusion_matrix(targets, preds,
                                             labels=range(len(CLASSES))).tolist(),
    }


def evaluate_checkpoint(ckpt_path: Path, test_loader, device, out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, ckpt = load_checkpoint(ckpt_path, device)
    probs, targets = predict_loader(model, test_loader, device)
    metrics = compute_metrics(probs, targets)
    report = classification_report(targets, probs.argmax(1), labels=range(len(CLASSES)),
                                   target_names=CLASSES, digits=4, zero_division=0)
    (out_dir / "classification_report.txt").write_text(report)
    name = Path(ckpt_path).stem
    plot_confusion(np.array(metrics["confusion_matrix"]), out_dir / "confusion_matrix.png",
                   f"{name} - test confusion matrix")
    plot_misclassified(test_loader, probs, targets, out_dir / "misclassified.png")
    df = test_loader.dataset.df.copy()
    df["pred"] = [CLASSES[i] for i in probs.argmax(1)]
    df["confidence"] = probs.max(1)
    df.to_csv(out_dir / "test_predictions.csv", index=False)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a checkpoint on the test split.")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="Default: results/<checkpoint name>/")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    args = ap.parse_args()
    device = get_device(args.device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    _, _, test_dl = build_loaders(args.data_dir, args.split_dir, ckpt["img_size"],
                                  args.batch_size, augment=False)
    out = args.out_dir or PROJECT_ROOT / "results" / args.checkpoint.stem
    metrics = evaluate_checkpoint(args.checkpoint, test_dl, device, out)
    save_json(metrics, Path(out) / "eval_metrics.json")
    print((Path(out) / "classification_report.txt").read_text())
    print(f"accuracy={metrics['accuracy']:.4f}  macro-F1={metrics['macro_f1']:.4f}  -> {out}")


if __name__ == "__main__":
    main()
