"""Collect results/<exp>/test_metrics.json from all runs into a comparison table
(results/comparison.csv + results/comparison.md) and a bar chart."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from utils import CLASSES, PROJECT_ROOT, load_json  # noqa: E402

RESULTS = PROJECT_ROOT / "results"

# Display order + human-readable description of each experiment.
EXPERIMENTS = {
    "baseline_cnn": "Baseline CNN (scratch, aug, class-weighted)",
    "resnet18_finetune": "ResNet-18 ImageNet, full fine-tune (improved)",
    "abl_no_augment": "A1: ResNet-18 without data augmentation",
    "abl_scratch": "A2: ResNet-18 from random init (no pretraining)",
    "abl_frozen": "A3: ResNet-18 frozen backbone (linear probe)",
    "abl_no_class_weights": "A4: ResNet-18 without class-weighted loss",
    "abl_baseline_no_augment": "A5: Baseline CNN without augmentation",
}


def bootstrap_ci(pred_csv: Path, n_boot: int = 2000, seed: int = 0):
    """95% percentile bootstrap CIs for accuracy and macro-F1 over test images."""
    df = pd.read_csv(pred_csv)
    y = df.label.map(CLASSES.index).to_numpy()
    p = df.pred.map(CLASSES.index).to_numpy()
    rng = np.random.default_rng(seed)
    accs, f1s = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        accs.append((y[i] == p[i]).mean())
        f1s.append(f1_score(y[i], p[i], average="macro", labels=range(len(CLASSES)),
                            zero_division=0))
    return tuple(np.percentile(accs, [2.5, 97.5])), tuple(np.percentile(f1s, [2.5, 97.5]))


def main() -> pd.DataFrame:
    rows = []
    for exp, desc in EXPERIMENTS.items():
        f = RESULTS / exp / "test_metrics.json"
        if not f.exists():
            continue
        m = load_json(f)
        acc_ci, f1_ci = bootstrap_ci(RESULTS / exp / "test_predictions.csv")
        rows.append({
            "acc_ci_low": acc_ci[0], "acc_ci_high": acc_ci[1],
            "f1_ci_low": f1_ci[0], "f1_ci_high": f1_ci[1],
            "experiment": exp, "description": desc,
            "test_acc": m["accuracy"], "macro_precision": m["macro_precision"],
            "macro_recall": m["macro_recall"], "macro_f1": m["macro_f1"],
            "trash_f1": m["per_class"]["trash"]["f1"],
            "best_val_f1": m["best_val_f1"], "best_epoch": m["best_epoch"],
            "epochs_run": m["epochs_run"], "trainable_params": m["params_trainable"],
            "train_min": m["train_minutes"],
        })
    if not rows:
        raise SystemExit("No finished experiments found in results/.")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "comparison.csv", index=False)

    md = ["| Experiment | Test Acc [95% CI] | Macro P | Macro R | Macro F1 [95% CI] | Trash F1 | Trainable params | Epochs (best) |",
          "|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples():
        md.append(f"| {r.description} | {r.test_acc:.3f} [{r.acc_ci_low:.3f}, {r.acc_ci_high:.3f}] | "
                  f"{r.macro_precision:.3f} | {r.macro_recall:.3f} | "
                  f"{r.macro_f1:.3f} [{r.f1_ci_low:.3f}, {r.f1_ci_high:.3f}] | {r.trash_f1:.3f} | "
                  f"{r.trainable_params:,} | {r.epochs_run} ({r.best_epoch}) |")
    (RESULTS / "comparison.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # Bar chart of accuracy and macro-F1.
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = range(len(df))
    ax.bar([i - 0.2 for i in x], df.test_acc, 0.4, label="Test accuracy")
    ax.bar([i + 0.2 for i in x], df.macro_f1, 0.4, label="Test macro-F1")
    for i, (a, f) in enumerate(zip(df.test_acc, df.macro_f1)):
        ax.text(i - 0.2, a + 0.01, f"{a:.2f}", ha="center", fontsize=8)
        ax.text(i + 0.2, f + 0.01, f"{f:.2f}", ha="center", fontsize=8)
    ax.set_xticks(list(x), df.experiment, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Model comparison on the TrashNet test split")
    fig.tight_layout()
    fig.savefig(RESULTS / "comparison.png", dpi=150)
    plt.close(fig)

    # Per-class F1 for every experiment.
    per_cls = pd.DataFrame({r["experiment"]: {c: load_json(
        RESULTS / r["experiment"] / "test_metrics.json")["per_class"][c]["f1"]
        for c in CLASSES} for r in rows})
    per_cls.to_csv(RESULTS / "per_class_f1.csv")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    per_cls.plot.bar(ax=ax, width=0.8)
    ax.set_ylabel("F1 (test)")
    ax.set_ylim(0, 1.05)
    ax.set_xticklabels(CLASSES, rotation=0)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Per-class F1 by experiment")
    fig.tight_layout()
    fig.savefig(RESULTS / "per_class_f1.png", dpi=150)
    plt.close(fig)
    return df


if __name__ == "__main__":
    main()
