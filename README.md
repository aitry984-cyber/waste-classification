# Waste Classification with CNNs and Transfer Learning (TrashNet)

Deep Learning (CS331) course project, LNMIIT. **Yogya Saraf (24UCC164)**. Instructor: Bharavi Mishra. Repository: https://github.com/aitry984-cyber/waste-classification

The project classifies photos of waste into the six TrashNet categories: **cardboard, glass, metal, paper, plastic and trash**. It compares a CNN trained from scratch (the baseline) with an ImageNet-pretrained **ResNet-18** fine-tuned on the data (the improved model), and runs **5 ablation experiments**. Every number below comes from `results/` and can be regenerated with one command.

| | Baseline CNN | **ResNet-18 (fine-tuned)** |
|---|---|---|
| Test accuracy | 0.620 | **0.916** |
| Test macro-F1 | 0.609 | **0.907** |

![Pipeline](docs/figures/pipeline.png)

## Problem statement
Sorting recyclables by hand is slow, unpleasant and error-prone, and contaminated recycling streams are often rejected. The task is: given one RGB photo of a single waste item, predict which of six material categories it belongs to. The dataset is small (about 2.5k images) and imbalanced (the *trash* class is about 5% of it), so the project focuses on how much pretraining, fine-tuning, augmentation and class weighting each contribute.

## Dataset
* **TrashNet** (Thung & Yang, 2016), MIT licence. It is downloaded automatically from the authors' Hugging Face mirror [`garythung/trashnet`](https://huggingface.co/datasets/garythung/trashnet) (original repository: [garythung/trashnet](https://github.com/garythung/trashnet)).
* 2,527 photos at 512×384, each showing one object on a white or grey background.
* **Cleaning (`src/data.py`):** every file is checked to open correctly; all files did. An MD5 check found **3 byte-identical image pairs filed under two different classes** (`glass115 = metal91`, `glass176 = plastic152`, `glass389 = plastic332`). These are label errors, so all 6 copies are removed, leaving **2,521 images**.
* **Split:** stratified 70/15/15 with seed 42, giving **1,764 train / 378 val / 379 test** images. An assertion checks that no file content appears in two splits. The split lists are committed in `data/splits/`, so every run uses exactly the same partition.

| | cardboard | glass | metal | paper | plastic | trash |
|---|---|---|---|---|---|---|
| images | 403 | 498 | 409 | 594 | 480 | 137 |

## Method
* **Pre-processing:** the shorter side is resized to 182 px and the image is centre-cropped to **160×160**, then normalised with ImageNet statistics. Training augmentation: RandomResizedCrop (scale 0.6–1.0), horizontal and vertical flips, ±20° rotation and ColorJitter.
* **Baseline CNN** (`src/models.py`): 4 blocks of [Conv3×3-BN-ReLU]×2 + MaxPool (32→64→128→256 channels), then global average pooling, Dropout 0.5 and an FC layer. 1.17 M parameters, trained from scratch.
* **Improved model:** torchvision ResNet-18 with ImageNet weights. The 1000-way head is replaced by Dropout 0.2 + FC(512→6) and the whole network is fine-tuned. 11.2 M parameters.
* **Training** (`src/train.py`): AdamW (weight decay 1e-4), cosine LR schedule, batch size 32, 15 epochs with early stopping (patience 5) on validation macro-F1, cross-entropy with inverse-frequency class weights and label smoothing 0.1, seed 42. The checkpoint with the best validation macro-F1 is kept and evaluated **once** on the test set.
* **Metrics:** accuracy, per-class and macro precision/recall/F1, confusion matrix, and 95% bootstrap confidence intervals (2,000 resamples of the test set).

![Architectures](docs/figures/architectures.png)

## Results (test set, n = 379)

| Experiment | Test Acc [95% CI] | Macro P | Macro R | Macro F1 [95% CI] | Trash F1 | Trainable params |
|---|---|---|---|---|---|---|
| Baseline CNN (scratch, aug, class-weighted) | 0.620 [0.570, 0.668] | 0.646 | 0.644 | 0.609 [0.559, 0.654] | 0.337 | 1,174,758 |
| **ResNet-18 ImageNet, full fine-tune (improved)** | **0.916 [0.887, 0.942]** | 0.898 | 0.921 | **0.907 [0.873, 0.939]** | 0.844 | 11,179,590 |
| A1: ResNet-18 without data augmentation | 0.921 [0.892, 0.947] | 0.917 | 0.912 | 0.914 [0.880, 0.943] | 0.872 | 11,179,590 |
| A2: ResNet-18 from random init (no pretraining) | 0.689 [0.644, 0.734] | 0.675 | 0.693 | 0.664 [0.616, 0.709] | 0.435 | 11,179,590 |
| A3: ResNet-18 frozen backbone (linear probe) | 0.702 [0.657, 0.747] | 0.697 | 0.695 | 0.675 [0.627, 0.722] | 0.387 | 3,078 |
| A4: ResNet-18 without class-weighted loss | 0.923 [0.897, 0.950] | 0.932 | 0.905 | 0.916 [0.880, 0.945] | 0.865 | 11,179,590 |
| A5: Baseline CNN without augmentation | 0.752 [0.710, 0.794] | 0.732 | 0.753 | 0.733 [0.686, 0.777] | 0.545 | 1,174,758 |

Full table: [`results/comparison.md`](results/comparison.md). Per-run outputs (config, history, logs, curves, confusion matrix, failure cases, predictions) are in `results/<experiment>/`.

![Comparison](results/comparison.png)

**Main findings**
1. **ImageNet pretraining is the biggest factor.** The same ResNet-18 scores 0.916 with pretrained weights and 0.689 from random initialisation (A2). The confidence intervals do not overlap.
2. **Fine-tuning the whole network matters.** A frozen backbone with only a linear head (A3, 3k trainable parameters) reaches 0.702, compared with 0.916 for full fine-tuning.
3. **Augmentation and class weighting made no measurable difference for ResNet-18** (A1 and A4 lie within the confidence interval of the main model). Class weighting does change the error profile on the rare class: *trash* recall rises from 0.80 to 0.95 while precision falls from 0.94 to 0.76.
4. **Heavy augmentation hurt the from-scratch baseline under the 15-epoch budget** (0.620 with augmentation vs 0.752 without, A5). The augmented CNN was still underfitting: its final training accuracy (0.58) was below its validation accuracy (0.59).

**Failure cases** (`results/resnet18_finetune/misclassified.png`): transparent plastic bottles confused with glass, shiny round lids confused between glass and metal, flat grey or dark-printed cardboard confused with paper, and crumpled foil labelled *trash* predicted as *metal* (the label itself is ambiguous).

## Installation
```bash
git clone https://github.com/aitry984-cyber/waste-classification.git && cd waste-classification
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Tested with Python 3.14, PyTorch 2.15 and torchvision 0.29 on an Apple M1 (MPS). CUDA and CPU are selected automatically.

## Dataset setup
```bash
python src/download_data.py   # downloads + extracts to data/raw/dataset-resized/
python src/data.py            # cleaning + stratified splits -> data/splits/, results/dataset_summary.json
```

## Training
Reproduce everything (7 runs; 31 min on an Apple M1 in our run, faster on a cloud GPU):
```bash
bash scripts/run_all.sh        # defaults: 15 epochs, 160 px
```
Train a single model:
```bash
python src/train.py --exp-name resnet18_finetune --model resnet18 --lr 3e-4 --epochs 15 --img-size 160 --patience 5
python src/train.py --exp-name baseline_cnn --model baseline_cnn --lr 1e-3 --epochs 15 --img-size 160 --patience 5
```
Ablation flags: `--no-pretrained`, `--freeze-backbone`, `--no-augment`, `--no-class-weights`. Run `python src/train.py -h` for every option.
To run on a cloud GPU instead, open [`notebooks/train_colab_kaggle.ipynb`](notebooks/train_colab_kaggle.ipynb) in Google Colab or Kaggle.

## Evaluation
```bash
python src/evaluate.py --checkpoint models/resnet18_finetune.pt   # report + confusion matrix
python src/compare.py                                              # comparison table/plots for all runs
```

## Predicting a new image
```bash
python src/predict.py path/to/photo.jpg
# data/raw/dataset-resized/cardboard/cardboard10.jpg: CARDBOARD (93.3%)  | next: trash 3.7%, glass 1.1%
```
`--checkpoint` selects another model and `--top-k` sets how many alternative classes to show. Unreadable files are reported, and the script exits with status 1.

## Tests
```bash
pytest -q     # forward passes, split integrity, class weights, 1-epoch train -> evaluate -> predict
```

## Project structure
```
src/
  download_data.py   dataset download (Hugging Face mirror)
  data.py            cleaning, duplicate removal, stratified split, Dataset/transforms/loaders
  models.py          BaselineCNN, ResNet-18 builder
  train.py           training loop, early stopping, checkpointing, final test evaluation
  evaluate.py        metrics, confusion matrix, training curves, failure-case grid
  predict.py         command-line inference on new images
  compare.py         comparison table, bootstrap CIs, comparison plots
  utils.py           seeding, device selection, logging
scripts/run_all.sh   reproduces all 7 experiments
scripts/make_figures.py  dataset/pipeline/architecture figures (docs/figures/)
data/splits/         committed train/val/test lists (raw images are not committed)
models/              resnet18_finetune.pt and baseline_cnn.pt (other checkpoints regenerate)
results/             per-experiment outputs + comparison.{md,csv,png}, per_class_f1.{csv,png}
notebooks/           Colab/Kaggle notebook
docs/                report (DOCX/PDF), presentation (PPTX), figures
tests/               pytest suite
```

## Limitations
* Single seed and a single test split of 379 images: differences under about 3 points lie inside the bootstrap confidence intervals (see A1 and A4).
* Compute budget: 15 epochs at 160 px on a laptop GPU. The from-scratch models (baseline, A2) were still improving and would likely gain from longer training.
* TrashNet photos show one object on a plain background under controlled lighting, so performance on cluttered real-world scenes (conveyor belts, bins) is untested and probably lower.
* *Trash* has only 20 test images, so its per-class metrics are noisy.

## References
* G. Thung, M. Yang. *Classification of Trash for Recyclability Status.* CS229 Project Report, Stanford, 2016.
* K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016.
* J. Deng et al. *ImageNet: A Large-Scale Hierarchical Image Database.* CVPR 2009.
