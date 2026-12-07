"""Dataset scanning, cleaning, stratified splitting, transforms and DataLoaders.

Pipeline
--------
1. ``scan_dataset``   - walk ``<root>/<class>/*.jpg``, verify each image opens.
2. ``remove_conflicting_duplicates`` - TrashNet contains byte-identical images
   filed under two different classes; both copies are dropped (label noise).
3. ``make_splits``    - stratified 70/15/15 split with a fixed seed, written to
   ``data/splits/*.csv`` so every experiment uses the identical partition.
4. ``build_loaders``  - DataLoaders with train-time augmentation (optional).
"""
from __future__ import annotations

import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from utils import CLASSES, PROJECT_ROOT, get_logger

DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "dataset-resized"
DEFAULT_SPLIT_DIR = PROJECT_ROOT / "data" / "splits"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_EXTS = {".jpg", ".jpeg", ".png"}

log = get_logger("data")


# --------------------------------------------------------------------------- #
# Scanning / cleaning / splitting
# --------------------------------------------------------------------------- #
def scan_dataset(root: Path) -> pd.DataFrame:
    """Return a DataFrame (path, label, label_idx, md5) of every readable image."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {root}\n"
            "Run `python src/download_data.py` first (see README, 'Dataset setup')."
        )
    rows, unreadable = [], []
    for idx, cls in enumerate(CLASSES):
        cdir = root / cls
        if not cdir.is_dir():
            raise FileNotFoundError(f"Expected class folder missing: {cdir}")
        for p in sorted(cdir.iterdir()):
            if p.suffix.lower() not in IMG_EXTS:
                continue
            try:
                with Image.open(p) as im:
                    im.verify()
            except Exception:  # corrupted / unreadable file
                unreadable.append(str(p))
                continue
            md5 = hashlib.md5(p.read_bytes()).hexdigest()
            rows.append({"path": str(p.relative_to(root)), "label": cls,
                         "label_idx": idx, "md5": md5})
    if unreadable:
        log.warning("Skipped %d unreadable images: %s", len(unreadable), unreadable)
    return pd.DataFrame(rows)


def remove_conflicting_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, list[list[str]]]:
    """Drop byte-identical files. Duplicates with conflicting labels are removed
    entirely; same-label duplicates keep a single copy (prevents split leakage)."""
    groups = defaultdict(list)
    for i, r in df.iterrows():
        groups[r.md5].append(i)
    drop, report = [], []
    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        labels = set(df.loc[idxs, "label"])
        report.append(df.loc[idxs, "path"].tolist())
        drop.extend(idxs if len(labels) > 1 else idxs[1:])
    return df.drop(index=drop).reset_index(drop=True), report


def make_splits(data_dir: Path = DEFAULT_DATA_DIR, split_dir: Path = DEFAULT_SPLIT_DIR,
                val_frac: float = 0.15, test_frac: float = 0.15, seed: int = 42) -> dict:
    """Create stratified train/val/test CSVs and return summary statistics."""
    df = scan_dataset(data_dir)
    n_total = len(df)
    df, dups = remove_conflicting_duplicates(df)
    train_df, temp_df = train_test_split(
        df, test_size=val_frac + test_frac, stratify=df.label, random_state=seed)
    val_df, test_df = train_test_split(
        temp_df, test_size=test_frac / (val_frac + test_frac),
        stratify=temp_df.label, random_state=seed)

    # Leakage guard: no file content may appear in two splits.
    s_tr, s_va, s_te = set(train_df.md5), set(val_df.md5), set(test_df.md5)
    assert not (s_tr & s_va or s_tr & s_te or s_va & s_te), "Leakage between splits!"

    split_dir = Path(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)
    cols = ["path", "label", "label_idx"]
    for name, d in [("train", train_df), ("val", val_df), ("test", test_df)]:
        d.sort_values("path")[cols].to_csv(split_dir / f"{name}.csv", index=False)

    summary = {
        "images_found": n_total,
        "duplicate_groups_removed": dups,
        "images_after_cleaning": len(df),
        "per_class": {
            name: dict(Counter(d.label)) for name, d in
            [("all", df), ("train", train_df), ("val", val_df), ("test", test_df)]
        },
        "sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "seed": seed,
    }
    return summary


# --------------------------------------------------------------------------- #
# Torch dataset / transforms / loaders
# --------------------------------------------------------------------------- #
class WasteDataset(Dataset):
    """Images listed in a split CSV. Images are optionally pre-resized and kept
    in RAM (2.5k small images ~ 0.3 GB) so epochs are not I/O bound."""

    def __init__(self, csv_path: Path, data_dir: Path, transform=None,
                 cache_size: int | None = 256):
        self.df = pd.read_csv(csv_path)
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.cache_size = cache_size
        self._cache: dict[int, Image.Image] = {}

    def __len__(self) -> int:
        return len(self.df)

    def _load(self, i: int) -> Image.Image:
        if i in self._cache:
            return self._cache[i]
        img = Image.open(self.data_dir / self.df.path.iloc[i]).convert("RGB")
        if self.cache_size:
            # Resize shorter side to cache_size (aspect ratio kept). All later
            # crops/augmentations operate on this image.
            img = transforms.functional.resize(img, self.cache_size)
            self._cache[i] = img
        return img

    def __getitem__(self, i: int):
        img = self._load(i)
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.df.label_idx.iloc[i])

    @property
    def targets(self) -> np.ndarray:
        return self.df.label_idx.to_numpy()


def get_transforms(img_size: int = 224, augment: bool = True):
    """Train transform (augmented or not) and eval transform."""
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    eval_tf = transforms.Compose([
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        normalize,
    ])
    if not augment:
        return eval_tf, eval_tf
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
        transforms.ToTensor(),
        normalize,
    ])
    return train_tf, eval_tf


def class_weights(targets: np.ndarray, n_classes: int = len(CLASSES)) -> torch.Tensor:
    """Inverse-frequency weights, normalised to mean 1 (for CrossEntropyLoss)."""
    counts = np.maximum(np.bincount(targets, minlength=n_classes), 1).astype(np.float64)
    w = counts.sum() / (n_classes * counts)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def build_loaders(data_dir: Path = DEFAULT_DATA_DIR, split_dir: Path = DEFAULT_SPLIT_DIR,
                  img_size: int = 224, batch_size: int = 32, augment: bool = True,
                  num_workers: int = 0, subset: int | None = None, seed: int = 42):
    """Return (train, val, test) DataLoaders. ``subset`` limits every split to
    N images (smoke tests only)."""
    split_dir = Path(split_dir)
    if not (split_dir / "train.csv").exists():
        log.info("Split files not found - creating them in %s", split_dir)
        make_splits(data_dir, split_dir, seed=seed)
    train_tf, eval_tf = get_transforms(img_size, augment)
    cache = max(img_size, int(img_size * 256 / 224))
    ds = {
        "train": WasteDataset(split_dir / "train.csv", data_dir, train_tf, cache),
        "val": WasteDataset(split_dir / "val.csv", data_dir, eval_tf, cache),
        "test": WasteDataset(split_dir / "test.csv", data_dir, eval_tf, cache),
    }
    if subset:
        for d in ds.values():
            d.df = d.df.groupby("label", group_keys=False).apply(
                lambda g: g.head(max(1, subset // len(CLASSES)))).reset_index(drop=True)
    g = torch.Generator().manual_seed(seed)
    pin = torch.cuda.is_available()
    persistent = num_workers > 0
    loaders = (
        DataLoader(ds["train"], batch_size, shuffle=True, num_workers=num_workers,
                   generator=g, pin_memory=pin, persistent_workers=persistent),
        DataLoader(ds["val"], batch_size, shuffle=False, num_workers=num_workers,
                   pin_memory=pin, persistent_workers=persistent),
        DataLoader(ds["test"], batch_size, shuffle=False, num_workers=num_workers,
                   pin_memory=pin, persistent_workers=persistent),
    )
    return loaders


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Clean TrashNet and create stratified splits.")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    from utils import save_json
    summary = make_splits(args.data_dir, args.split_dir, seed=args.seed)
    save_json(summary, PROJECT_ROOT / "results" / "dataset_summary.json")
    log.info("Images found: %d | after cleaning: %d | splits: %s",
             summary["images_found"], summary["images_after_cleaning"], summary["sizes"])
    for grp in summary["duplicate_groups_removed"]:
        log.info("Removed duplicate group: %s", grp)
