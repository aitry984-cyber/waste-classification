"""Fast checks of the whole pipeline (run: pytest -q). Needs the dataset."""
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data import DEFAULT_DATA_DIR, DEFAULT_SPLIT_DIR, build_loaders, class_weights  # noqa: E402
from models import build_model  # noqa: E402
from utils import CLASSES  # noqa: E402

needs_data = pytest.mark.skipif(not DEFAULT_DATA_DIR.exists(),
                                reason="dataset not downloaded")


@pytest.mark.parametrize("name", ["baseline_cnn", "resnet18"])
def test_forward_shape(name):
    model = build_model(name, len(CLASSES), pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, len(CLASSES))


def test_frozen_backbone_only_head_trainable():
    model = build_model("resnet18", pretrained=False, freeze_backbone=True)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(n.startswith("fc.") for n in trainable)


def test_class_weights_upweight_rare_class():
    import numpy as np
    w = class_weights(np.array([0] * 90 + [5] * 10))
    assert w[5] > w[0]


@needs_data
def test_splits_disjoint_and_stratified():
    dfs = {s: pd.read_csv(DEFAULT_SPLIT_DIR / f"{s}.csv") for s in ["train", "val", "test"]}
    paths = [set(d.path) for d in dfs.values()]
    assert not (paths[0] & paths[1] or paths[0] & paths[2] or paths[1] & paths[2])
    for d in dfs.values():
        assert set(d.label) == set(CLASSES)
    frac = dfs["test"].label.value_counts(normalize=True)
    full = pd.concat(dfs.values()).label.value_counts(normalize=True)
    assert (frac - full).abs().max() < 0.02


@needs_data
def test_loader_batch():
    train_dl, _, _ = build_loaders(batch_size=4, subset=12)
    x, y = next(iter(train_dl))
    assert x.shape == (4, 3, 224, 224) and y.dtype == torch.int64


@needs_data
def test_train_evaluate_predict_end_to_end(tmp_path):
    import train
    from predict import predict_image
    from evaluate import load_checkpoint
    m = train.main(["--exp-name", "pytest_run", "--model", "baseline_cnn", "--epochs", "1",
                    "--subset", "24", "--batch-size", "8", "--device", "cpu",
                    "--results-dir", str(tmp_path / "res"), "--models-dir", str(tmp_path / "mod")])
    assert 0.0 <= m["accuracy"] <= 1.0
    out = tmp_path / "res" / "pytest_run"
    for f in ["config.json", "history.csv", "test_metrics.json", "confusion_matrix.png",
              "training_curves.png", "classification_report.txt"]:
        assert (out / f).exists(), f
    model, ckpt = load_checkpoint(tmp_path / "mod" / "pytest_run.pt", torch.device("cpu"))
    img = next((DEFAULT_DATA_DIR / "glass").glob("*.jpg"))
    ranked = predict_image(img, model, ckpt["classes"], ckpt["img_size"], torch.device("cpu"))
    assert ranked[0][0] in CLASSES and abs(sum(p for _, p in ranked) - 1) < 1.0
