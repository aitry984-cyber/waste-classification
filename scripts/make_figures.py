"""Static figures for the report/slides: class distribution, sample images,
pipeline diagram and model-architecture diagram -> docs/figures/."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from utils import CLASSES  # noqa: E402

OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "data" / "raw" / "dataset-resized"
SPLITS = ROOT / "data" / "splits"


def class_distribution():
    df = pd.concat([pd.read_csv(SPLITS / f"{s}.csv").assign(split=s)
                    for s in ["train", "val", "test"]])
    tab = df.groupby(["label", "split"]).size().unstack()[["train", "val", "test"]]
    tab = tab.loc[CLASSES]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    tab.plot.bar(stacked=True, ax=ax, color=["#2b6cb0", "#68a0d8", "#b7d3ee"], width=0.7)
    for i, total in enumerate(tab.sum(axis=1)):
        ax.text(i, total + 8, str(total), ha="center", fontsize=9)
    ax.set_xticklabels(CLASSES, rotation=0)
    ax.set_xlabel("")
    ax.set_ylabel("Images")
    ax.set_title("TrashNet class distribution after cleaning (n = %d)" % len(df))
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, tab.sum(axis=1).max() * 1.12)
    fig.tight_layout()
    fig.savefig(OUT / "class_distribution.png", dpi=170)
    plt.close(fig)


def sample_grid():
    fig, axes = plt.subplots(2, 6, figsize=(12, 4.2))
    for j, c in enumerate(CLASSES):
        files = sorted((DATA / c).glob("*.jpg"))
        for i, f in enumerate([files[5], files[40]]):
            axes[i, j].imshow(Image.open(f))
            axes[i, j].axis("off")
        axes[0, j].set_title(c, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "sample_images.png", dpi=130)
    plt.close(fig)


def _box(ax, x, y, w, h, text, color, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec="#2d3748", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True)


def _arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12,
                                 color="#2d3748", lw=1.2))


def pipeline_diagram():
    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    steps = [
        ("TrashNet\n2,527 images\n6 classes", "#e2e8f0"),
        ("Cleaning\nverify images,\ndrop 3 cross-label\nduplicate pairs", "#fefcbf"),
        ("Stratified split\n70 / 15 / 15\nseed 42\nleakage check", "#fefcbf"),
        ("Pre-processing\nresize, crop 160 px,\naugment (train),\nImageNet normalise", "#c6f6d5"),
        ("Model\nBaseline CNN or\nResNet-18\n(transfer learning)", "#bee3f8"),
        ("Training\nAdamW + cosine LR,\nweighted CE,\nlabel smoothing", "#bee3f8"),
        ("Evaluation\nacc, P, R, macro-F1,\nconfusion matrix,\nfailure cases", "#fed7e2"),
    ]
    w, h, gap = 1.45, 2.0, 0.22
    for i, (t, c) in enumerate(steps):
        x = 0.1 + i * (w + gap)
        _box(ax, x, 0.6, w, h, t, c, fs=8.5)
        if i:
            _arrow(ax, x - gap, 1.6, x, 1.6)
    ax.text(6, 0.2, "Best checkpoint (highest validation macro-F1) -> predict.py for new images",
            ha="center", fontsize=9, style="italic")
    fig.tight_layout()
    fig.savefig(OUT / "pipeline.png", dpi=170)
    plt.close(fig)


def architecture_diagram():
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.2))
    # Baseline CNN
    ax = axes[0]
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 2)
    ax.axis("off")
    ax.set_title("Baseline CNN (trained from scratch, 1.17 M parameters)", fontsize=11, loc="left")
    blocks = [("Input\n3x160x160", "#e2e8f0"), ("Block 1\n2x[Conv3x3-BN-ReLU]\n32 ch + MaxPool", "#bee3f8"),
              ("Block 2\n64 ch\n+ MaxPool", "#bee3f8"), ("Block 3\n128 ch\n+ MaxPool", "#bee3f8"),
              ("Block 4\n256 ch\n+ MaxPool", "#bee3f8"), ("Global\nAvgPool\n256-d", "#c6f6d5"),
              ("Dropout 0.5\nFC 256->6", "#fed7e2")]
    w, gap = 1.5, 0.15
    for i, (t, c) in enumerate(blocks):
        x = 0.1 + i * (w + gap)
        _box(ax, x, 0.25, w, 1.4, t, c, fs=8.5)
        if i:
            _arrow(ax, x - gap, 0.95, x, 0.95)
    # ResNet-18
    ax = axes[1]
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 2)
    ax.axis("off")
    ax.set_title("ResNet-18 transfer learning (ImageNet weights, 11.2 M parameters)",
                 fontsize=11, loc="left")
    blocks = [("Input\n3x160x160", "#e2e8f0"), ("Stem\nConv7x7, 64\nBN-ReLU-MaxPool", "#bee3f8"),
              ("Stage 1\n2 residual\nblocks, 64", "#bee3f8"), ("Stage 2\n2 blocks\n128", "#bee3f8"),
              ("Stage 3\n2 blocks\n256", "#bee3f8"), ("Stage 4\n2 blocks\n512 + GAP", "#bee3f8"),
              ("New head\nDropout 0.2\nFC 512->6", "#fed7e2")]
    for i, (t, c) in enumerate(blocks):
        x = 0.1 + i * (w + gap)
        _box(ax, x, 0.25, w, 1.4, t, c, fs=8.5)
        if i:
            _arrow(ax, x - gap, 0.95, x, 0.95)
    fig.tight_layout()
    fig.savefig(OUT / "architectures.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    class_distribution()
    sample_grid()
    pipeline_diagram()
    architecture_diagram()
    print("Figures written to", OUT)
