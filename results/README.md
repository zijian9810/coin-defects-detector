# Default experiment results

Our [development split](../processed_data/supervised_5fold.csv) of the [public CoinDefect6k dataset](../README.md#data) contains 880 images, with 176 in each fold. The first three rows pool one held-out decision per image. Our default PatchCore report uses one cutoff fitted on all 880 images. The [rotation comparison](patchcore/README.md) reports both PatchCore variants with five-fold calibration.

| Method | Defect F1 | Good accepted | False alarms | Missed defects | Defects found | Reports |
|---|---:|---:|---:|---:|---:|---|
| [I-JEPA linear probe (last four blocks + BatchNorm)](ijepa_linear_probe/results.json) | **89.72%** | 510 | 21 | 48 | 301 | [All four probes](../README.md#i-jepa-linear-probe) · [Matrix](ijepa_linear_probe/confusion_matrix.png) · [Breakdown](ijepa_linear_probe/breakdowns.csv) |
| [I-JEPA patch kNN](ijepa_patch_knn/results.json) | **83.90%** | 469 | 62 | 52 | 297 | [Matrix](ijepa_patch_knn/confusion_matrix.png) · [Breakdown](ijepa_patch_knn/breakdowns.csv) |
| [ResNet-18 whole-coin kNN](resnet18_global_knn/results.json) | **83.43%** | 493 | 38 | 72 | 277 | [Matrix](resnet18_global_knn/confusion_matrix.png) · [Breakdown](resnet18_global_knn/breakdowns.csv) |
| [PatchCore with rotation (full validation)](patchcore/results.json) | **91.29%** | 512 | 19 | 40 | 309 | [Matrix](patchcore/confusion_matrix.png) · [Breakdown](patchcore/breakdowns.csv) |

With [five-fold calibration](patchcore/README.md), the same PatchCore scores give [**90.64% F1**](patchcore/confusion_matrix_5fold.png), 305 detections, 44 misses and 19 false alarms. The [main comparison](../README.md#experiments) uses this estimate.

Rows in each confusion matrix are actual classes. Columns are predicted classes. Both axes list good first. The [evaluator](../evaluation/evaluation.py) calculates pooled F1 as `2 × TP / (2 × TP + FP + FN)`, with defects as positives.

## How scores become predictions

- The [linear probes](ijepa_linear_probe/README.md#how-the-probe-works) train on the other four folds and flag a coin when its estimated defect probability exceeds 50%. We use this fixed cutoff for all four probes.
- The [two kNN methods](../experiments/utils/knn.py) use the same 4,243 good references and identical aligned images. Each fold’s cutoff maximizes F1 over the distinct scores of the other 704 images. Scores at or above the cutoff predict defects. The higher cutoff wins a tie. The separate `final_threshold` in each JSON uses all 880 images and is reserved for future use.
- [PatchCore](patchcore/README.md) builds its memory bank from good references. It uses validation labels to maximize F1, taking the lower threshold on a tie. Its reported F1 can be optimistic because the same labels determine the cutoff and the score.

## Where the methods differ

The [paired kNN counts](paired_comparison.csv) show 247 defects caught by both methods, 50 by I-JEPA alone, 30 by ResNet-18 alone and 22 missed by both. The two methods differ in both encoder and scoring rule, so this comparison cannot isolate either effect.

I-JEPA patch kNN found the most damaged coins. It caught **82 of 101**, compared with 69 for default PatchCore, 67 for the probe and 49 for ResNet-18. For partially erased sevens, patch kNN caught **4 of 17**, the probe and default PatchCore each caught 16, and ResNet-18 caught all 17.

In the [capture-date breakdown](ijepa_linear_probe/breakdowns.csv), all 338 images from March 16 were defective and all 128 from March 27 were good. The black mask removes exterior cues, but lighting and shadows on the coin may still identify the session. These folds do not establish performance on a new capture day. The separate 880-image final test set remains unused.

## I-JEPA patch kNN

The [encoder](../experiments/ijepa_patch_knn.py) sees the entire aligned image once. It returns a 16 × 16 grid with a 1,280-dimensional vector per cell. Each cell covers 14 × 14 pixels.

1. Include cells touching the coin. For each cell, find the four closest good vectors by cosine distance at the same position on the same face. Skip cells with fewer than four eligible references.
2. Average the four distances at each position. The image score is the mean of the three largest valid cell scores.
3. After the [default run](../README.md#run-an-experiment), use `python -m evaluation.visualization --index 0` for the dirt example or `--index 85` for the partially erased building. The [two heatmaps](../README.md#i-jepa) outline the three contributing patches in cyan.

The run scored 169,386 cells and skipped 170 coin-overlapping cells with too few references. Every image had at least 140 valid cells. The local `patch_matches.npz` and `global_matches.npz` files store neighbor indices into `image_index.csv` and distances in `predictions.csv` order.

## Reproducing the run

- Both kNN methods and the probe used 224 × 224 RGB with mean and standard deviation 0.5 per channel. kNN ran on MPS in batches of 12. The probe ran on CPU. PatchCore used MPS, batch size 8 and 128 × 128 RGB with ImageNet normalization. Its memory bank was selected on CPU.
- Versions on Apple silicon included Python 3.12.2, PyTorch 2.15.0, torchvision 0.29.2, NumPy 1.26.4, Pillow 10.4.0, SciPy 1.13.1, scikit-learn 1.5.1 and Matplotlib 3.9.2. Different devices can change floating-point results.
- Use a fresh `--cache-dir` for kNN or `--feature-cache` for the probe if you replace inputs in place.

```sh
# Recalculate the I-JEPA report from a default run without encoding images again.
python -m evaluation.evaluation replay --scores results/ijepa_patch_knn/local/scores.csv \
    --output-dir results/ijepa_patch_knn/local/replay --method "I-JEPA patch kNN" --k 4 --m 3

# Run the synthetic tests without photos or weights.
python -m unittest discover -s tests -v
```

If test discovery hits an OpenMP error with macOS Anaconda, load PyTorch first with `python -c 'import torch, unittest; unittest.main(module=None)' discover -s tests -v`.
