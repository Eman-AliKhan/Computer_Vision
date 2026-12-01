# Image Classification Assignments — Pizza / Steak / Sushi

**Name:** Eman Ali Khan
**Roll Number:** 23P-0022

Two image-classification experiments on a 3-class dataset (`pizza`, `steak`, `sushi`, 300 images total, 512x512 RGB). The provided `train/`/`test/` split is recombined into a single pool and evaluated with **RepeatedStratifiedKFold** cross-validation (5 folds x 10 repeats) instead, as required by the assignment.

```
assigns/
├── dataset_raw/                 # recombined pizza_steak_sushi dataset (train/ + test/)
├── common/
│   ├── data_utils.py             # loads & recombines train/test into one pool
│   └── eval_utils.py             # shared CV metrics, confusion matrix, example mining
├── assignment1_bovw_sift/
│   └── run_assignment1.py        # Dense SIFT + Bag-of-Visual-Words + Linear SVM
├── assignment2_cnn_svm/
│   └── run_assignment2.py        # Pretrained CNN/ViT embeddings + Linear SVM
├── outputs/
│   ├── assignment1/              # results CSV/JSON, confusion matrix, example grids
│   └── assignment2/              # results CSV/JSON, confusion matrix, example grids
├── report/                       # written report for email submission
└── requirements.txt
```

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

(Python 3.11 is used because `torch`/`timm` wheels were not yet available for newer Python releases at the time of writing.)

## Assignment 1 — Dense SIFT + Bag-of-Visual-Words + Linear SVM

**Method.** Dense SIFT descriptors are extracted on a fixed 16px grid over each image (resized to 256x256), giving 256 128-D descriptors per image. For each vocabulary size **K ∈ {10, 50, 100, 200, 400}**, a visual vocabulary is built with `MiniBatchKMeans(K)` over descriptors pooled from the whole dataset (an unsupervised step — no labels are used, so this does not leak test labels; the same way Assignment 2 treats the pretrained CNN backbone as a fixed, frozen feature extractor). Each image is then encoded as an L2-normalized K-bin histogram of visual-word assignments. A **Linear SVM** is trained/evaluated per K via `RepeatedStratifiedKFold` (5-fold, 10 repeats).

Run:
```bash
python assignment1_bovw_sift/run_assignment1.py
```

### Results (RepeatedStratifiedKFold, 5-fold x 10 repeats, mean ± std)

| K | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|----------|--------------------|------------------|------------|
| 10  | 0.471 ± 0.054 | 0.467 ± 0.059 | 0.469 ± 0.054 | 0.462 ± 0.055 |
| 50  | 0.548 ± 0.064 | 0.551 ± 0.067 | 0.549 ± 0.064 | 0.543 ± 0.065 |
| 100 | 0.541 ± 0.060 | 0.546 ± 0.061 | 0.541 ± 0.060 | 0.538 ± 0.060 |
| 200 | 0.534 ± 0.047 | 0.540 ± 0.050 | 0.535 ± 0.047 | 0.532 ± 0.046 |
| 400 | 0.602 ± 0.047 | 0.607 ± 0.047 | 0.602 ± 0.047 | 0.599 ± 0.047 |

Best K: **400** (accuracy 0.602). Accuracy generally improves with a larger vocabulary — a finer-grained codebook captures more texture/shape variation in the dense SIFT descriptors, at the cost of higher-dimensional, sparser histograms. Confusion matrix and top-10 highest-confidence positive/negative images per class for K=400 are saved under `outputs/assignment1/`. The confusion matrix shows pizza and sushi are the most confused pair, which matches the visual example grids (both have round, top-down plated compositions when photographed from above).

## Assignment 2 — Pretrained CNN Image Encodings + Linear SVM

**Method.** Five ImageNet-pretrained backbones (loaded via [`timm`](https://github.com/huggingface/pytorch-image-models), weights mirrored from Hugging Face) are used as frozen feature extractors — the classification head is removed and the global-pooled penultimate features are taken as the image embedding. A **Linear SVM** is trained/evaluated per model via `RepeatedStratifiedKFold` (5-fold, 10 repeats).

| Model | Architecture | Pretraining |
|---|---|---|
| `resnet50.a1_in1k` | ResNet-50 | ImageNet-1K |
| `efficientnet_b0.ra_in1k` | EfficientNet-B0 | ImageNet-1K |
| `mobilenetv3_large_100.ra_in1k` | MobileNetV3-Large | ImageNet-1K |
| `convnext_tiny.fb_in22k` | ConvNeXt-Tiny | ImageNet-21K |
| `vit_base_patch16_224.augreg_in21k` | ViT-Base/16 | ImageNet-21K |

Run:
```bash
python assignment2_cnn_svm/run_assignment2.py
```

### Results (RepeatedStratifiedKFold, 5-fold x 10 repeats, mean ± std)

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|----------|--------------------|------------------|------------|
| resnet50.a1_in1k | 0.949 ± 0.025 | 0.952 ± 0.023 | 0.949 ± 0.025 | 0.949 ± 0.025 |
| efficientnet_b0.ra_in1k | 0.949 ± 0.026 | 0.952 ± 0.024 | 0.949 ± 0.026 | 0.949 ± 0.026 |
| mobilenetv3_large_100.ra_in1k | 0.957 ± 0.021 | 0.959 ± 0.020 | 0.957 ± 0.020 | 0.957 ± 0.021 |
| convnext_tiny.fb_in22k | **0.983 ± 0.016** | **0.984 ± 0.015** | **0.983 ± 0.015** | **0.983 ± 0.016** |
| vit_base_patch16_224.augreg_in21k | 0.982 ± 0.015 | 0.982 ± 0.015 | 0.982 ± 0.015 | 0.982 ± 0.015 |

Best model: **convnext_tiny.fb_in22k** (accuracy 0.983). All 5 frozen pretrained backbones comfortably outperform the Dense SIFT BoVW pipeline, confirming that ImageNet-pretrained features transfer well even to this small, visually distinct 3-class food dataset. The two models pretrained on ImageNet-21K (ConvNeXt-Tiny, ViT-Base) slightly edge out the ImageNet-1K models, and all convolutional/transformer backbones comfortably separate the classes; the confusion matrix for the best model shows only 4 total misclassifications out of 300 images. Confusion matrix and top-10 highest-confidence positive/negative images per class for the best model are saved under `outputs/assignment2/`.

## Positive/Negative example convention

For a class *c*: **positive** examples are the true members of *c* with the highest SVM decision-function score for *c* (most confidently correct); **negative** examples are the non-members with the highest decision-function score for *c* (hardest / most confusing false positives).
