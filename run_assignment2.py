"""
Assignment 2: Image classification with pretrained-CNN image encodings -> Linear SVM.

Pipeline
--------
1. Recombine the given train/ and test/ splits into a single pool of images.
2. For each of 5 pretrained backbones (all pretrained on ImageNet-1K or
   ImageNet-21K, as required -- see MODEL_SPECS below), extract a fixed,
   frozen embedding for every image (global-pooled penultimate features).
3. For each model: RepeatedStratifiedKFold(5-fold, 10 repeats) CV with a
   Linear SVM on top of the frozen embeddings, reporting mean/std accuracy,
   macro precision, macro recall, macro F1.
4. For the best-performing model: one StratifiedKFold out-of-fold pass to
   produce a confusion matrix and the top-10 highest-confidence
   positive/negative images per class.

Models (name contains "1k" or "21k" per the assignment's requirement):
  - resnet50.a1_in1k            (ResNet-50, ImageNet-1K)
  - efficientnet_b0.ra_in1k     (EfficientNet-B0, ImageNet-1K)
  - convnext_tiny.fb_in22k      (ConvNeXt-Tiny, ImageNet-21K)
  - vit_base_patch16_224.augreg_in21k   (ViT-Base/16, ImageNet-21K)
  - mobilenetv3_large_100.ra_in1k       (MobileNetV3-Large, ImageNet-1K)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.data_utils import CLASS_NAMES, load_image_paths
from common.eval_utils import oof_predictions, plot_confusion_matrix, repeated_cv_metrics, save_top_images

ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT / "dataset_raw"
OUT_DIR = ROOT / "outputs" / "assignment2"

MODEL_SPECS = [
    "resnet50.a1_in1k",
    "efficientnet_b0.ra_in1k",
    "convnext_tiny.fb_in22k",
    "vit_base_patch16_224.augreg_in21k",
    "mobilenetv3_large_100.ra_in1k",
]
N_SPLITS = 5
N_REPEATS = 10
RANDOM_STATE = 42
BATCH_SIZE = 16


def extract_embeddings(model_name, paths):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = timm.create_model(model_name, pretrained=True, num_classes=0)
    model.eval().to(device)
    cfg = timm.data.resolve_data_config({}, model=model)
    transform = timm.data.create_transform(**cfg)

    feats = []
    with torch.no_grad():
        for i in range(0, len(paths), BATCH_SIZE):
            batch_paths = paths[i:i + BATCH_SIZE]
            imgs = torch.stack([transform(Image.open(p).convert("RGB")) for p in batch_paths]).to(device)
            out = model(imgs)
            feats.append(out.cpu().numpy())
    return np.concatenate(feats, axis=0)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths, y = load_image_paths(DATASET_ROOT)
    print(f"Loaded {len(paths)} images across {len(CLASS_NAMES)} classes: {CLASS_NAMES}")

    results = {}
    features_by_model = {}
    best_model, best_acc = None, -1.0

    for model_name in MODEL_SPECS:
        print(f"\n=== Model: {model_name} ===")
        t0 = time.time()
        X = extract_embeddings(model_name, paths)
        print(f"  embeddings {X.shape} extracted in {time.time() - t0:.1f}s")

        metrics = repeated_cv_metrics(X, y, n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
        results[model_name] = metrics
        features_by_model[model_name] = X
        print(f"  accuracy={metrics['accuracy'][0]:.4f}+-{metrics['accuracy'][1]:.4f}  "
              f"precision={metrics['precision_macro'][0]:.4f}  "
              f"recall={metrics['recall_macro'][0]:.4f}  "
              f"f1={metrics['f1_macro'][0]:.4f}")

        if metrics["accuracy"][0] > best_acc:
            best_acc, best_model = metrics["accuracy"][0], model_name

    with open(OUT_DIR / "results_by_model.json", "w") as f:
        json.dump(results, f, indent=2)

    rows = [{
        "model": m,
        "accuracy_mean": r["accuracy"][0], "accuracy_std": r["accuracy"][1],
        "precision_mean": r["precision_macro"][0], "precision_std": r["precision_macro"][1],
        "recall_mean": r["recall_macro"][0], "recall_std": r["recall_macro"][1],
        "f1_mean": r["f1_macro"][0], "f1_std": r["f1_macro"][1],
    } for m, r in results.items()]
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "results_by_model.csv", index=False)
    print("\nFinal results table (RepeatedStratifiedKFold, 5-fold x 10 repeats):")
    print(df.to_string(index=False))

    print(f"\nBest model by mean accuracy: {best_model} (acc={best_acc:.4f})")
    X_best = features_by_model[best_model]
    cm, oof_pred, oof_scores = oof_predictions(X_best, y, n_splits=N_SPLITS, random_state=RANDOM_STATE)
    safe_name = best_model.replace("/", "_")
    plot_confusion_matrix(
        cm, CLASS_NAMES, OUT_DIR / f"confusion_matrix_{safe_name}.png",
        f"{best_model} embeddings + Linear SVM",
    )
    save_top_images(paths, y, oof_scores, CLASS_NAMES, OUT_DIR / f"examples_{safe_name}", k=10)

    with open(OUT_DIR / "best_model.json", "w") as f:
        json.dump({"best_model": best_model, "accuracy": best_acc}, f, indent=2)

    print(f"\nAll outputs written to {OUT_DIR}")


if __name__ == "__main__":
    main()
