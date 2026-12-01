"""
Assignment 1: Image classification with Dense SIFT -> Bag-of-Visual-Words -> Linear SVM.

Pipeline
--------
1. Recombine the given train/ and test/ splits into a single pool of images.
2. Extract dense SIFT descriptors on a fixed grid for every image.
3. Build a visual vocabulary (MiniBatchKMeans) for each K in {10,50,100,200,400}.
   The vocabulary is unsupervised (no labels used), so it is built once from the
   full image pool -- the same way Assignment 2 uses a frozen, pretrained CNN
   backbone. Only the final Linear SVM is fit/evaluated inside cross-validation.
4. Encode every image as an L2-normalized BoVW histogram for each K.
5. For every K: RepeatedStratifiedKFold(5-fold, 10 repeats) CV with a Linear SVM,
   reporting mean/std accuracy, macro precision, macro recall, macro F1.
6. For the best-performing K: one StratifiedKFold out-of-fold pass to produce a
   confusion matrix and the top-10 highest-confidence positive/negative images
   per class.
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.data_utils import CLASS_NAMES, load_image_paths
from common.eval_utils import oof_predictions, plot_confusion_matrix, repeated_cv_metrics, save_top_images

ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT / "dataset_raw"
OUT_DIR = ROOT / "outputs" / "assignment1"

IMG_SIZE = 256
STEP = 16
KEYPOINT_SIZE = 16
K_VALUES = [10, 50, 100, 200, 400]
N_SPLITS = 5
N_REPEATS = 10
RANDOM_STATE = 42


def dense_keypoints(img_size, step, kp_size):
    kps = []
    for y in range(step // 2, img_size, step):
        for x in range(step // 2, img_size, step):
            kps.append(cv2.KeyPoint(float(x), float(y), float(kp_size)))
    return kps


def extract_dense_sift(paths, img_size=IMG_SIZE, step=STEP, kp_size=KEYPOINT_SIZE):
    sift = cv2.SIFT_create()
    kps = dense_keypoints(img_size, step, kp_size)
    all_descs = []
    for p in paths:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (img_size, img_size))
        _, descs = sift.compute(img, kps)
        if descs is None:
            descs = np.zeros((len(kps), 128), dtype=np.float32)
        all_descs.append(descs.astype(np.float32))
    return all_descs


def build_vocab(descs_list, k, sample_cap=80000, random_state=RANDOM_STATE):
    stacked = np.concatenate(descs_list, axis=0)
    if len(stacked) > sample_cap:
        rng = np.random.RandomState(random_state)
        idx = rng.choice(len(stacked), sample_cap, replace=False)
        stacked = stacked[idx]
    km = MiniBatchKMeans(n_clusters=k, random_state=random_state, batch_size=1024, n_init=5)
    km.fit(stacked)
    return km


def bovw_histograms(descs_list, km):
    k = km.n_clusters
    feats = np.zeros((len(descs_list), k), dtype=np.float32)
    for i, d in enumerate(descs_list):
        labels = km.predict(d)
        hist, _ = np.histogram(labels, bins=np.arange(k + 1))
        norm = np.linalg.norm(hist)
        feats[i] = hist / norm if norm > 0 else hist
    return feats


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths, y = load_image_paths(DATASET_ROOT)
    print(f"Loaded {len(paths)} images across {len(CLASS_NAMES)} classes: {CLASS_NAMES}")

    print("Extracting dense SIFT descriptors for all images...")
    t0 = time.time()
    descs_list = extract_dense_sift(paths)
    print(f"  done in {time.time() - t0:.1f}s "
          f"({descs_list[0].shape[0]} descriptors/image, {descs_list[0].shape[1]}-D)")

    results = {}
    features_by_k = {}
    best_k, best_acc = None, -1.0

    for k in K_VALUES:
        print(f"\n=== Visual vocabulary size K={k} ===")
        t0 = time.time()
        km = build_vocab(descs_list, k)
        X = bovw_histograms(descs_list, km)
        print(f"  vocabulary + encoding in {time.time() - t0:.1f}s")

        metrics = repeated_cv_metrics(X, y, n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
        results[k] = metrics
        features_by_k[k] = X
        print(f"  accuracy={metrics['accuracy'][0]:.4f}+-{metrics['accuracy'][1]:.4f}  "
              f"precision={metrics['precision_macro'][0]:.4f}  "
              f"recall={metrics['recall_macro'][0]:.4f}  "
              f"f1={metrics['f1_macro'][0]:.4f}")

        if metrics["accuracy"][0] > best_acc:
            best_acc, best_k = metrics["accuracy"][0], k

    with open(OUT_DIR / "results_by_k.json", "w") as f:
        json.dump(results, f, indent=2)

    rows = [{
        "K": k,
        "accuracy_mean": m["accuracy"][0], "accuracy_std": m["accuracy"][1],
        "precision_mean": m["precision_macro"][0], "precision_std": m["precision_macro"][1],
        "recall_mean": m["recall_macro"][0], "recall_std": m["recall_macro"][1],
        "f1_mean": m["f1_macro"][0], "f1_std": m["f1_macro"][1],
    } for k, m in results.items()]
    df = pd.DataFrame(rows).sort_values("K")
    df.to_csv(OUT_DIR / "results_by_k.csv", index=False)
    print("\nFinal results table (RepeatedStratifiedKFold, 5-fold x 10 repeats):")
    print(df.to_string(index=False))

    print(f"\nBest K by mean accuracy: {best_k} (acc={best_acc:.4f})")
    X_best = features_by_k[best_k]
    cm, oof_pred, oof_scores = oof_predictions(X_best, y, n_splits=N_SPLITS, random_state=RANDOM_STATE)
    plot_confusion_matrix(
        cm, CLASS_NAMES, OUT_DIR / f"confusion_matrix_K{best_k}.png",
        f"Dense SIFT + BoVW (K={best_k}) + Linear SVM",
    )
    save_top_images(paths, y, oof_scores, CLASS_NAMES, OUT_DIR / f"examples_K{best_k}", k=10)

    with open(OUT_DIR / "best_k.json", "w") as f:
        json.dump({"best_k": best_k, "accuracy": best_acc}, f, indent=2)

    print(f"\nAll outputs written to {OUT_DIR}")


if __name__ == "__main__":
    main()
