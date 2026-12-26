# Reproducing the four experiments

This guide walks you through reproducing the [results in the root README](../README.md#experiments) from a fresh checkout. You will run both kNN detectors, compare PatchCore with and without rotation, and train four linear probes.

Each diagram follows the same coin with a partially erased building. Read the top row from left to right to see how the model scores the coin. The bottom row shows how that score becomes a prediction in one of the five folds.

## Setup

Use Python 3.12 and run the commands from the repository root in the same Bash or Zsh terminal. The first command checks out Meta’s I-JEPA code at the version recorded in this repository. If you have a ZIP with `vendor/ijepa/src/` already included, skip that command.

```sh
git submodule update --init vendor/ijepa
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt \
  'anomalib[core]==2.0.0' 'openvino==2025.4.1' 'timm==1.0.32' \
  'numpy<2' 'opencv-python<4.12'
```

### Get the photographs

Download `dataset_public_manufacturing_defects.zip` and `dataset_public_circulation_quality.zip` from [CoinDefect6k on Zenodo](https://zenodo.org/records/18773634). Extract both into the same directory. Replace `/path/to/coin-data` below with the [parent of the two extracted folders](data.md#load-the-split).

```sh
export DATA="/path/to/coin-data"

python - <<'PY'
import os
from pathlib import Path
from coin_data import load_dataset

root = Path(os.environ["DATA"])
reference, development = load_dataset(root)
assert all((root / row["image_id"]).is_file() for row in development)
print(len(reference), len(development))  # 4243 880
PY
```

Check that the output is `4243 880`. The [supplied split](../processed_data/supervised_5fold.csv) assigns the 880 development images to five folds of 176. The other 880 test images stay out of all four experiments.

The scripts call [`prepare()`](data.md#load-and-cache-images) to set the background to pure black. The first call caches each required image size and orientation. Subsequent calls reuse matching inputs.

### Get the pretrained weights

Download the two checkpoints into `pretrained/` using their original filenames. Both I-JEPA experiments use the same checkpoint. PatchCore downloads its own ResNet-18 weights through `timm` on first use.

```sh
mkdir -p pretrained
curl -fL https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-rsb-weights/resnet18_a1_0-d63eafa0.pth \
  -o pretrained/resnet18_a1_0-d63eafa0.pth
curl -fL https://dl.fbaipublicfiles.com/ijepa/IN1K-vit.h.14-300e.pth.tar \
  -o pretrained/IN1K-vit.h.14-300e.pth.tar
```

Allow about 10 GB for the I-JEPA checkpoint and 8 GB for the kNN cache, in addition to the photographs and Python environment.

## Unsupervised anomaly detection

All three detectors use the 4,243 good training images as references. For each fold, [calibration](evaluation.md#calibration) selects the threshold that maximizes F1 on the other 704 development images. Each coin gets one held-out prediction.

### 1. ResNet-18 whole-coin kNN

[ResNet-18](../experiments/resnet18_global_knn.py) represents the whole coin with one vector. For the coin below, the four closest good coins showing the same face give a mean cosine distance of **0.0192**.

[![ResNet-18 turns an aligned coin into 512 features. The mean cosine distance to its four nearest good coins is compared with the cutoff chosen on the other four folds.](assets/resnet18-knn-pipeline.png)](assets/resnet18-knn-pipeline.png)

```sh
python -m experiments.resnet18_global_knn --dataset-root "$DATA" --k 4
```

Read `f1` and `auroc` in `.coin-cache/resnet18_global_knn/results.json`.

### 2. I-JEPA patch kNN

[I-JEPA](../experiments/ijepa_patch_knn.py) compares each patch with good patches at the same position on the same face. The patch score is the mean cosine distance to the four closest matches. The three outlined patches over the faded building give a mean score of **0.0717**.

[![I-JEPA produces a 16 by 16 grid. Each patch has four matching neighbors. The three largest patch scores are averaged and compared with the held-out cutoff.](assets/ijepa-knn-pipeline.png)](assets/ijepa-knn-pipeline.png)

```sh
python -m experiments.ijepa_patch_knn --dataset-root "$DATA" --k 4 --m 3
```

Read `f1` and `auroc` in `.coin-cache/ijepa_patch_knn/results.json`. To recreate the two [example heatmaps](../README.md#i-jepa), run the following commands after scoring.

```sh
python -m evaluation.evaluation heatmap --index 0
python -m evaluation.evaluation heatmap --index 85
```

Open `map_0.png` and `map_85.png` in `.coin-cache/ijepa_patch_knn/` to see the dirt and partially erased building examples.

### 3. PatchCore

Run the [baseline](../experiments/patchcore.py) at the photographed angles first, then repeat with rotation alignment. Only `--no-rotation` changes. Both runs use 128 × 128 images, a pretrained ResNet-18, batches of eight, seed 42 and a memory bank containing 0.1% of the reference patches.

[![PatchCore builds a separate memory bank for each orientation using ResNet-18 layers 2 and 3. Each patch can match anywhere in the bank. The largest nearest-neighbor distance is reweighted and compared with the fold cutoff.](assets/patchcore-pipeline.png)](assets/patchcore-pipeline.png)

```sh
python -m experiments.patchcore --dataset-root "$DATA" --coreset-device cpu --no-rotation
python -m experiments.patchcore --dataset-root "$DATA" --coreset-device cpu
```

**Use the line beginning `Five-fold F1` near the end of each run.** Leave `--threshold` unset so the script prints this line. The JSON reports in `.coin-cache/patchcore/no_rotation/` and `.coin-cache/patchcore/` use one cutoff fitted on all 880 images, which can give a different F1.

## Supervised classification

### 4. I-JEPA linear probes

Run the [probe comparison](../experiments/ijepa_linear_probe.py) on the original, unrotated 224 × 224 images. The encoder stays frozen. Each fold trains a classifier on 704 images and evaluates it on the other 176. The classifiers use a fixed decision boundary and skip threshold calibration.

[![Frozen I-JEPA supplies block 32 or blocks 29 through 32. Each representation feeds a linear classifier with or without BatchNorm. A score above zero predicts defective.](assets/ijepa-probe-pipeline.png)](assets/ijepa-probe-pipeline.png)

```sh
python -m experiments.ijepa_linear_probe --dataset-root "$DATA" --compare --epochs 40
```

`--compare` trains all four combinations of encoder blocks and BatchNorm. They use the same learning rate (0.01), batch size (32) and seed (42). In `.coin-cache/ijepa_linear_probe/comparison_40/comparison.csv`, `blocks=32` means the final block and `blocks=29-32` means the last four blocks. The `batch_norm` column identifies the two variants of each.

## DINOv1

The [archived notebook](../archive/dino/benchmark/run_experiment.ipynb) runs four supervised linear probes and patch kNN on the 880 development images. Install the root requirements plus `ipykernel` and `pandas`. Put the [DINOv1 ViT-B/16 weights](https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth) at `pretrained/dino_vitbase16_pretrain.pth` and the two dataset folders at the repository root, or set the paths in the first cell.

The [linear probe](../experiments/dino_linear_probe.py) and [patch kNN](../experiments/dino_patch_knn.py) share the [DINO feature extractor](../experiments/utils/dino_features.py). Run both experiments from the repository root.

```sh
python -m experiments.dino_linear_probe --dataset-root "$DATA" --compare
python -m experiments.dino_patch_knn --dataset-root "$DATA" --device cpu
```

- **Linear probes.** `--compare` runs all four DINO heads on the same unrotated features. Use block 12 alone (768 features) or blocks 9–12 together (3,072 features), each with or without BatchNorm. Results go to `.coin-cache/dino_linear_probe/comparison_40/`.
- **Patch kNN.** On a 14 × 14 grid, each valid patch is matched to four aligned, same-face reference patches at the same position. The three highest patch scores determine the image score. Results go to `.coin-cache/dino_patch_knn/`.

Both commands accept `--checkpoint PATH` and `--cache-dir PATH`. The notebook checks the development split and the decisions reconstructed from saved scores before exporting [pooled metrics](../archive/dino/benchmark/pooled_metrics.csv) and [per-fold metrics](../archive/dino/benchmark/fold_metrics.csv).

For a separate input normalization check, pass `--normalization imagenet` to the two DINO experiments. This retains the black mask, changes the channel statistics and writes separate reports with an `_imagenet` suffix. The [earlier voting experiment](../archive/dino/results/run_experiment.ipynb) used different inputs and a different BatchNorm protocol.

## Illumination notebooks

Open the notebooks from a local checkout with Jupyter, pandas and the model dependencies above. If the two dataset folders and `pretrained/` live outside the checkout, set `COIN_DATA` to their parent directory or put that path in `.coin-cache/dataset_root.txt`.

- [Background bias](../results/background_bias/run_experiment.ipynb) writes brightness measurements and matched five-fold scores for the complete background, full image and coin alone to [results/background_bias](../results/background_bias/).
- [Illumination correction](../results/illumination_correction/run_experiment.ipynb) compares four frozen DINO linear probes (Final, Final + BN, Last 4, Last 4 + BN) and three anomaly detectors (DINO Patch kNN, ResNet-18 Global kNN, PatchCore). Each uses the full exterior, the entire photograph and the coin alone with Original and Quadratic inputs, for 42 runs. Set `MODE` to `"smoke"` for a small workflow check or `"full"` for the complete split, then rerun Section 0.

Full runs save summary tables in [results/illumination_correction](../results/illumination_correction/). The coin tables keep their original names. The background and full-image tables use `background_` and `full_image_` prefixes. Per-image predictions, fold metrics and confusion matrices stay in `.coin-cache/illumination_correction/full/<model>/`. Each model has six run folders, one for each combination of `background`, `full` or `coin` with `original` or `quadratic`. Run all six cells before computing the per-model table. The four probes share frozen features for identical inputs. The uncorrected coin baselines in Sections 2.1–2.3 use saved full-split predictions if available. On a fresh checkout these cells train the classifiers. With all predictions present, run Section 0 and Sections 6–7 to regenerate the summaries and plots without training. Smoke mode keeps its reports and sampled image lists in `.coin-cache/smoke/`. The original [DINOv1 benchmark](../archive/dino/benchmark/run_experiment.ipynb) is in the [DINO archive](../archive/dino/README.md).

## Check your results

Compare your runs with the [reported results](../README.md#experiments) below. We [calculate F1](evaluation.md#evaluation-and-visualization) once from all 880 held-out predictions and AUROC from the raw scores. The JSON and CSV files store fractions, so 0.8343 corresponds to 83.43%.

| Experiment | F1 | AUROC |
|---|---:|---:|
| ResNet-18 whole-coin kNN | 83.43% | 92.31% |
| I-JEPA patch kNN | 83.90% | 95.39% |
| PatchCore without rotation | 81.90% | 91.09% |
| PatchCore with rotation | 90.64% | 96.29% |
| Final block without BatchNorm | 79.39% | 90.86% |
| Final block with BatchNorm | 87.50% | 96.15% |
| Last four blocks without BatchNorm | 64.48% | 84.70% |
| Last four blocks with BatchNorm | 89.72% | 96.74% |

The original runs used Apple silicon with PyTorch 2.15.0 and torchvision 0.29.2. Both kNN encoders and PatchCore ran on MPS. PatchCore selected its memory bank on the CPU, and the linear probes ran entirely on the CPU. The detector commands automatically select CUDA, MPS or CPU. Different hardware and library versions can affect the scores.

### Print all eight scores together

After completing the runs above, you can print your results in table order. This optional check uses [`cross_fit()` and `metrics()`](evaluation.md) on the scores your detectors just produced. It reads the four supervised scores from your probe comparison.

```sh
python - <<'PY'
from coin_data.dataset import read_csv
from evaluation.calibration import cross_fit
from evaluation.evaluation import metrics

def show(name, result):
    print(f"{name:<32} {float(result['f1']):7.2%} {float(result['auroc']):7.2%}")

print(f"{'Experiment':<32}      F1   AUROC")
for run in ["resnet18_global_knn", "ijepa_patch_knn", "patchcore/no_rotation", "patchcore"]:
    rows = read_csv(f".coin-cache/{run}/predictions.csv")
    actual = [int(row["actual"]) for row in rows]
    scores = [float(row["anomaly_score"]) for row in rows]
    folds = [int(row["fold"]) for row in rows]
    predicted, _ = cross_fit(actual, scores, folds)
    show(run, metrics(actual, predicted, scores))

for row in read_csv(".coin-cache/ijepa_linear_probe/comparison_40/comparison.csv"):
    show(f"Blocks {row['blocks']}, BatchNorm {row['batch_norm']}", row)
PY
```
