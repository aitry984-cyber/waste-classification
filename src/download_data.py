"""Download the TrashNet dataset (Thung & Yang, 2016; MIT licence).

Source: the authors' Hugging Face mirror, https://huggingface.co/datasets/garythung/trashnet
(original repository: https://github.com/garythung/trashnet).

Usage:  python src/download_data.py
Result: data/raw/dataset-resized/{cardboard,glass,metal,paper,plastic,trash}/*.jpg
"""
from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

from utils import CLASSES, PROJECT_ROOT

RAW_DIR = PROJECT_ROOT / "data" / "raw"
TARGET = RAW_DIR / "dataset-resized"


def main() -> None:
    if TARGET.exists() and all((TARGET / c).is_dir() for c in CLASSES):
        print(f"Dataset already present at {TARGET}")
        return
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        sys.exit("huggingface_hub is required: pip install huggingface_hub")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading dataset-resized.zip (~42 MB) from Hugging Face ...")
    zpath = hf_hub_download("garythung/trashnet", "dataset-resized.zip",
                            repo_type="dataset", local_dir=str(RAW_DIR))
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(RAW_DIR)
    shutil.rmtree(RAW_DIR / "__MACOSX", ignore_errors=True)
    for c in CLASSES:
        n = len(list((TARGET / c).glob("*.jpg")))
        print(f"  {c:10s} {n:4d} images")
    print(f"Done -> {TARGET}")


if __name__ == "__main__":
    main()
