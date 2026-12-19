# PatchCore baseline and rotation comparison

[PatchCore](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf#page=5) detects anomalies by comparing **local patches** of an image with examples from good coins. Our implementation uses ResNet-18 to extract patch features and stores a representative sample in a memory bank. For each patch on a new coin, PatchCore finds the nearest match in the bank. The patch farthest from its nearest match has the greatest influence on the coin’s anomaly score.

## Why orientation matters

The coins were photographed at different angles. The [CoinDefect6k benchmark](https://github.com/sbobek/coindefect6k/blob/main/coindefect6k_dataset_benchmark_anomalib.ipynb) preserves these orientations, so the same roofline can run horizontally in one photo and vertically in another.

PatchCore can find a match anywhere on a reference coin, but rotating an edge can change its ResNet-18 features. If the memory bank contains few examples of the roofline at that angle, the intact roofline may receive a high anomaly score.

## How we tested alignment

We proposed [rotating each coin](../../coin_data/preprocess.py) to match a template for its face before extracting patches. With the roofline consistently oriented, we expected a missing segment to stand out more clearly.

The authors evaluated manufacturing defects and circulation quality separately. We adapted their [unaligned baseline](https://github.com/sbobek/coindefect6k/blob/main/coindefect6k_results_summary.ipynb) to the combined [public dataset](../../README.md#data). In the [second variant](../../experiments/patchcore.py), we aligned all 4,243 reference images and 880 development images, keeping every other setting fixed.

## Five-fold results

| Five-fold calibration | F1 | AUROC |
|---|---:|---:|
| [Without rotation](no_rotation/thresholds_5fold.csv) | 81.90% | 91.09% |
| [With rotation](thresholds_5fold.csv) | 90.64% | 96.29% |

Both runs used black backgrounds, 128 × 128 images and ImageNet normalization. We built a separate memory bank for each run by sampling 0.1% of the patch features from layers 2 and 3 of the same pretrained ResNet-18. Each bank held 1,086 patches. We used Anomalib 2.0.0, seed 42 and batches of eight images.

For each fold, [calibration](../../evaluation/calibration.py) selects the F1-maximizing cutoff on the other four folds. The [main comparison](../../README.md#experiments) pools the held-out predictions for F1 and uses the raw scores for AUROC.

[Five-fold confusion matrix without rotation](no_rotation/confusion_matrix_5fold.png) · [With rotation](confusion_matrix_5fold.png)

## Reproduce the comparison

Follow the [setup instructions](../../README.md#setup) and install the [PatchCore dependencies](../../README.md#run-an-experiment). Run both commands from the repository root.

```sh
python -m experiments.patchcore --dataset-root "$DATA" --no-rotation
python -m experiments.patchcore --dataset-root "$DATA"
```

The script prints the five-fold metrics after the validation report. The baseline writes to `results/patchcore/local/no_rotation/`. The aligned run writes to `results/patchcore/local/`.

## Full validation reports

Our reports [without rotation](no_rotation/results.json) and [with rotation](results.json) use a single cutoff selected on all 880 images. Their F1 scores can be optimistic because the same labels determine the threshold and the result. AUROC stays the same under either calibration procedure.
