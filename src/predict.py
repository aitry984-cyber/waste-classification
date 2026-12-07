"""Classify one or more new images with a trained checkpoint.

Example:
    python src/predict.py --checkpoint models/resnet18_finetune.pt path/to/image.jpg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError

from data import get_transforms
from evaluate import load_checkpoint
from utils import PROJECT_ROOT, get_device

DEFAULT_CKPT = PROJECT_ROOT / "models" / "resnet18_finetune.pt"


@torch.no_grad()
def predict_image(image_path: Path, model, classes, img_size: int, device, top_k: int = 3):
    """Return a list of (class, probability) pairs sorted by probability."""
    try:
        img = Image.open(image_path).convert("RGB")
    except (FileNotFoundError, UnidentifiedImageError) as e:
        raise ValueError(f"Cannot read image '{image_path}': {e}") from e
    _, eval_tf = get_transforms(img_size, augment=False)
    probs = torch.softmax(model(eval_tf(img).unsqueeze(0).to(device)), 1)[0].cpu()
    top = probs.topk(min(top_k, len(classes)))
    return [(classes[i], float(p)) for p, i in zip(top.values, top.indices)]


def main() -> None:
    ap = argparse.ArgumentParser(description="Predict the waste category of image(s).")
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = get_device(args.device)
    try:
        model, ckpt = load_checkpoint(args.checkpoint, device)
    except FileNotFoundError as e:
        sys.exit(str(e))
    status = 0
    for path in args.images:
        try:
            ranked = predict_image(path, model, ckpt["classes"], ckpt["img_size"],
                                   device, args.top_k)
        except ValueError as e:
            print(f"[error] {e}", file=sys.stderr)
            status = 1
            continue
        label, conf = ranked[0]
        alts = ", ".join(f"{c} {p:.1%}" for c, p in ranked[1:])
        print(f"{path}: {label.upper()} ({conf:.1%})" + (f"  | next: {alts}" if alts else ""))
    sys.exit(status)


if __name__ == "__main__":
    main()
