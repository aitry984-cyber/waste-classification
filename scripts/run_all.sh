#!/usr/bin/env bash
# Reproduce every experiment in the report (baseline, improved model, 5 ablations).
# Usage: bash scripts/run_all.sh [EPOCHS] [IMG_SIZE]   (defaults 15, 160 - the settings used in the report)
set -euo pipefail
cd "$(dirname "$0")/.."
EPOCHS="${1:-15}"
IMG="${2:-160}"
PY="${PYTHON:-python}"
WORKERS="${NUM_WORKERS:-0}"

$PY src/download_data.py
$PY src/data.py                      # cleaning + stratified splits (seed 42)

COMMON="--epochs $EPOCHS --img-size $IMG --patience 5 --num-workers $WORKERS"
# Baseline and improved model
$PY src/train.py --exp-name baseline_cnn          --model baseline_cnn --lr 1e-3 $COMMON
$PY src/train.py --exp-name resnet18_finetune     --model resnet18     --lr 3e-4 $COMMON
# Ablations: each changes one factor relative to resnet18_finetune (A5: relative to baseline_cnn).
# A3 (linear probe) uses lr 1e-3 because only the new FC head is trained.
$PY src/train.py --exp-name abl_no_augment        --model resnet18     --lr 3e-4 --no-augment $COMMON
$PY src/train.py --exp-name abl_scratch           --model resnet18     --lr 3e-4 --no-pretrained $COMMON
$PY src/train.py --exp-name abl_frozen            --model resnet18     --lr 1e-3 --freeze-backbone $COMMON
$PY src/train.py --exp-name abl_no_class_weights  --model resnet18     --lr 3e-4 --no-class-weights $COMMON
$PY src/train.py --exp-name abl_baseline_no_augment --model baseline_cnn --lr 1e-3 --no-augment $COMMON

$PY src/compare.py
