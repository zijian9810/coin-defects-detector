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

## DINO and I-JEPA

The [executed DINO notebook](../DINO/results/run_experiment.ipynb) compares the two encoders on the same 880 development images. To rerun it, install `ipykernel` and `pandas` alongside the repository requirements. Set the data and checkpoint paths in the first cell, or place the dataset folders at the repository root and the [DINOv1 ViT-B/16 weights](https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth) at `DINO/pretrained/dino_vitbase16_pretrain.pth`. The notebook calls the same Python functions as these commands.

```sh
python -m DINO.experiments.dino_linear_probe --dataset-root "$DATA" --compare
python -m DINO.experiments.dino_patch_knn --dataset-root "$DATA" --device cpu
python -m DINO.experiments.compare_encoders
```

Both DINO commands accept `--checkpoint PATH` and `--cache-dir PATH`. With the default cache, the linear reports go to `.coin-cache/dino_linear_probe/comparison_40/` and patch reports to `.coin-cache/dino_patch_knn/`. Four probes share a single feature pass over unrotated images. The patch experiment uses the same aligned input cache as I-JEPA. The two encoders have different patch resolutions and model sizes, so their scores compare complete encoders.

| Setting | DINOv1 ViT-B/16 | I-JEPA ViT-H/14 |
|---|---|---|
| Final block | 12, 768 features | 32, 1,280 features |
| Last four blocks | 9–12, 3,072 features | 29–32, 5,120 features |
| Grid | 14 × 14 | 16 × 16 |
| Matched references per patch | 4 | 4 |
| Highest patch scores averaged | 3 | 3 |

For DINO the comparison checks each image ID, label, category and fold, then recomputes decisions from the saved logits and distances. By default it uses aggregate I-JEPA scores. For reproducibility, [the I-JEPA reference table](../DINO/configs/ijepa_reference.csv) contains the [published probe results](https://github.com/zijian9810/coin-defects-detector/blob/860d23a20e39716342ac147d5a09d1b149c6fd1f/results/ijepa_linear_probe/comparison.csv) and [patch results](https://github.com/zijian9810/coin-defects-detector/blob/860d23a20e39716342ac147d5a09d1b149c6fd1f/results/ijepa_patch_knn/results.json). Use `--ijepa-cache-dir .coin-cache` after running the four I-JEPA probes and patch kNN to validate I-JEPA predictions in the same way. The CSV records the source and the DINO minus I-JEPA differences in percentage points.

For a separate input normalization check, pass `--normalization imagenet` to the two DINO experiments. This retains the black mask, changes the channel statistics and writes separate reports with an `_imagenet` suffix. The [archived experiment](../DINO/archive/README.md) used different inputs and a different BatchNorm protocol.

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
