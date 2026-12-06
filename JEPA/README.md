# Frozen I-JEPA coin classifier

Classify manufacturing and circulation coin photographs as **good** (`0`) or **defective** (`1`) using a pretrained, frozen I-JEPA ViT-H/14 target encoder and a BatchNorm + linear head.

## Results

The figure contains exactly three confusion matrices: **original images at 40 epochs**, **transformed images at 40 epochs**, and **simple voting between those two 40-epoch models**. Each pools one held-out prediction for each of the same 880 development coins (531 good, 349 defective). Rows are actual classes and columns are predicted classes.

![Original images, transformed images and simple voting at 40 epochs](results/ijepa_sgd/confusion_matrices.png)

All heads use concatenated features from the last four frozen blocks, BatchNorm + linear, learning rate **0.01**, batch size 32, momentum 0, L2 coefficient 1/704 and seed 42. Voting averages the two uncalibrated defective-class probabilities:

```text
p = (sigmoid(original_logit) + sigmoid(transformed_logit)) / 2
predicted = defective if p > 0.5, otherwise good
```

Voting has a **1.8832% false positive rate** and **88.8252% defect recall**. There is no additional training for voting. The evaluator pairs records by image ID and verifies matching labels, categories, held-out folds, training settings, epochs and prediction checksums.

These are development results: thresholds and settings were selected after examining development examples/results. The separate 880-image final-test split has **not** been evaluated.

## Data and model

The existing [supervised manifest](../processed_data/supervised_5fold.csv) fixes the development split and five folds. Each head trains on 704 coins and validates on the other 176. The original `train/good` folders supply 4,243 good SSL coins. The remaining original test images form the 880-image final-test split. SSL/test manifests and generated images stay local.

The encoder uses Meta's [ImageNet-1K ViT-H/14 target checkpoint](https://dl.fbaipublicfiles.com/ijepa/IN1K-vit.h.14-300e.pth.tar). Average patch tokens separately within blocks 29–32, then concatenate the four 1,280-dimensional vectors into 5,120 features. Blocks 29–31 use their block outputs; block 32 uses its final pretrained layer normalization. **“Last four” describes feature extraction; all encoder blocks remain frozen.**

BatchNorm statistics are computed once from each fold's training coins and fixed during optimization and validation. Its scale and shift remain trainable. The linear layer starts with zero weights and bias. SGD minimizes mean `BCEWithLogitsLoss` plus L2 regularization on the linear weights and BatchNorm scale. A positive logit predicts defective.

Original photographs are converted to RGB, bilinearly resized to 224×224 and normalized with channel mean/std 0.5. Transformed grayscale images are replicated into three channels and use the same resize and normalization. These runs extract float32 encoder features and fit float64 CPU heads; recorded results used PyTorch 2.15.0. Device/library differences can slightly change features.

## Image transformation

1. Use only the 4,243 good SSL images to build two means: 2,176 building-side and 2,067 number-side images. Identify face and rotation by polar-image correlation against two SSL orientation templates. Convert to grayscale **before** bicubic rotation/translation, center at `(255.5, 255.5)` in a 512×512 image with black padding, and average in float64 before saving float32 means. There is no brightness normalization or geometric scaling here.
2. Align each development/test image to the corresponding template using the same procedure. These images do not contribute to either mean.
3. For `d = aligned_grayscale_coin − corresponding_mean`, apply the two display rules and take the minimum intensity:

```text
A = 255                                  if abs(d) < 40
A = 255 * (1 - clip(abs(d)^2/1000, 0, 1))  otherwise
B = 0 if d > 25 else 255
output = round(min(A, B))
```

This preserves the previous nonlinear scale. At this cutoff it already saturates to black, giving black pixels for `d <= -40` or `d > 25` and white pixels otherwise. Equality at +25 is white; equality at −40 is black. Preprocessing checks the rebuilt means against the recorded checksum.

## Running the experiment

Run from the repository root with Python 3.12. Put the checkpoint at `pretrained/IN1K-vit.h.14-300e.pth.tar`. Supply the parent of `dataset_public_manufacturing_defects/` and `dataset_public_circulation_quality/` as `--dataset-root`.

```bash
git submodule update --init JEPA/vendor/ijepa
python -m pip install -r JEPA/requirements-ijepa.txt
python JEPA/experiments/preprocess_coins.py --dataset-root /path/to/Dataset
python JEPA/experiments/run_linear_probe.py --variant original --dataset-root /path/to/Dataset
python JEPA/experiments/run_linear_probe.py --variant transformed
python JEPA/experiments/evaluate_voting.py
```

The last command rewrites **`JEPA/results/ijepa_sgd/confusion_matrices.png`** with exactly the three matrices above. Prediction records and metadata are generated locally under ignored `JEPA/runs/`; they are not separate published results. To redraw from existing local predictions, rerun only the last command. `--original`, `--transformed`, `--output-dir` and `--figure` override its paths.

[`configs/ijepa_linear_probe.yaml`](configs/ijepa_linear_probe.yaml) supports both experiments: shared paths and optimizer settings are specified once, the current run uses scalar `learning_rate`/`epochs`, and `grid_search` supplies the earlier sweep ranges. Choose original or transformed images with `--variant`; cache and output paths are derived automatically. The preprocessing method's fixed orientation references and checksum live with its implementation. `--config` selects an alternate training configuration. Paths are relative to the repository root. Fixed probes accept `--manifest`, `--checkpoint`, `--feature-cache` and `--output-dir` overrides. Feature caches validate ordered IDs, labels, folds, input variant and preprocessing version. Delete a cache after changing source image bytes or checkpoint weights. Datasets, checkpoints, transformed images, feature caches and intermediate run records are excluded from Git.

Use `run_linear_probe.py --variant transformed --epochs 20` to reproduce the earlier 20-epoch run, which is not included in the figure. Use `run_linear_probe.py --grid-search` to repeat the previous SGD sweep: layer 32 or last four blocks, each with or without BatchNorm, across the configured learning-rate and epoch lists. Its output stays in local `JEPA/runs/sgd_grid/`, separate from the published three-panel figure. Both modes accept the same path overrides and use the shared frozen feature cache.

The published results were checked by reproducing all 6,003 transformed images pixel-for-pixel, all three requested probe runs' logits and predictions exactly, and every 40-epoch voting probability. Fresh encoder samples also matched the cached features exactly.
