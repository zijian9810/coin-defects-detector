# Coin defect detection

Manufacturing defects can leave a coin’s design uneven or incomplete. In circulation, coins can pick up dirt and scratches or show signs of oxidation. Automated inspection must detect both kinds of problems while keeping false alarms low. We use the [CoinDefect6k dataset](https://zenodo.org/records/18773634) to compare four computer vision methods that classify a coin as **good** or **defective** from a single photograph.

| Good coin | Manufacturing defect | Circulation defect |
|:---:|:---:|:---:|
| ![Good coin with a clearly defined building to the right of the numeral 1](docs/assets/good.png) | ![Coin with part of the building to the right of the numeral 1 erased](docs/assets/manufacturing.png) | ![Coin with a dark spot of dirt beside the numeral 1](docs/assets/circulation.png) |
| Intact building to the right of the **1** | Partially erased building | Dark spot of dirt beside the **1** |

## Data

We combined the manufacturing defects and circulation quality subsets of [CoinDefect6k](https://zenodo.org/records/18773634) into a single dataset of 6,003 images captured on [Proditec’s VISIA inspection system](https://proditec.com/products/visia-high-speed-inspection-for-blanks-coins/). All 4,243 images of good coins from the original training sets served as references for anomaly detection. We [split the 1,760 original test images](processed_data/prepare_data.py) equally between development (880 images, 531 good and 349 defective) and final testing (880 images, 530 good and 350 defective). We then divided the [development set](processed_data/supervised_5fold.csv) into five folds of 176 images each. Both splits used the same random seed (42) and preserved the proportions of good coins and each defect type as closely as possible.

> **Remark.** The background varies by capture day, and some days in our development set include only good or only defective coins. To prevent models from using the background to infer the label, we [set it to pure black](coin_data/preprocess.py) for the coin inputs. Separate controls measure what the background alone can predict.

Szymon Bobek, Mehrdad Asadi, Sabri Manai, Najib Erbihi, Grzegorz J. Nalepa and Ann Nowe (2026). *CoinDefect6k: A Large-Scale Industrial Dataset for Multi-Class Visual Anomaly Detection* (version 1.0.0). Zenodo. [DOI 10.5281/zenodo.18773634](https://doi.org/10.5281/zenodo.18773634) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Illumination experiments

1. [Background bias](results/background_bias/run_experiment.ipynb) compares the full background, the entire image and the coin alone before and after illumination correction. [Background results](results/background_bias/)
2. [Illumination correction](results/illumination_correction/run_experiment.ipynb) compares original and quadratically corrected inputs for the complete background, full image and coin alone. [Correction results](results/illumination_correction/)

See the [notebook guide](docs/experiments.md#illumination-notebooks) for the smoke and full settings.

## Experiments

We evaluated four methods using five-fold cross-validation on all 880 development images. For anomaly detection, we tested ResNet-18 with whole-coin kNN, I-JEPA with patch-level kNN, and PatchCore with and without rotation alignment. For supervised classification, we compared four linear probes on frozen I-JEPA features.

[Reproduce all four experiments](docs/experiments.md) from the public photographs and compare your scores with the tables below.

The [archived DINOv1 benchmark](archive/dino/benchmark/run_experiment.ipynb) evaluates four linear probes and patch kNN with a frozen ViT-B/16 encoder. See the [pooled metrics](archive/dino/benchmark/pooled_metrics.csv), [five-fold results](archive/dino/benchmark/fold_metrics.csv), [run instructions](docs/experiments.md#dinov1) and [earlier voting experiment](archive/dino/results/run_experiment.ipynb).

### Unsupervised anomaly detection

These methods learn what a normal coin looks like from 4,243 good reference images. For each held-out fold, they use labels from the other four folds to [choose the threshold that maximizes F1](docs/evaluation.md#calibration). AUROC uses the raw anomaly scores.

#### ResNet-18

[ResNet-18](https://openaccess.thecvf.com/content_cvpr_2016/papers/He_Deep_Residual_Learning_CVPR_2016_paper.pdf) is an 18-layer convolutional neural network for image recognition. We use the [ImageNet-pretrained model](https://huggingface.co/timm/resnet18.a1_in1k) as a frozen feature extractor. Given an aligned 224 × 224 image, it returns **one 512-dimensional feature vector for the entire coin**.

We use k-nearest neighbors (kNN) to find the four closest good coins showing the same face (**k = 4**). To calculate the **coin score**, we average the four cosine distances between the input vector and its neighbors. A higher score means the coin looks less like its closest good matches.

| Experiment | F1 | AUROC |
|---|---:|---:|
| [ResNet-18 whole-coin kNN](experiments/resnet18_global_knn.py) | 83.43% | 92.31% |

#### I-JEPA

[I-JEPA](https://openaccess.thecvf.com/content/CVPR2023/papers/Assran_Self-Supervised_Learning_From_Images_With_a_Joint-Embedding_Predictive_Architecture_CVPR_2023_paper.pdf#page=3) (Image-based Joint-Embedding Predictive Architecture) learns visual features without labeled images. During pretraining, it uses visible regions of an image to predict the features of hidden regions.

For coin inspection, we freeze I-JEPA’s pretrained Vision Transformer (ViT-H/14) encoder. It processes each aligned 224 × 224 image in one pass and returns a **16 × 16 grid of feature vectors**, one for each 14 × 14 pixel patch.

We use k-nearest neighbors (kNN) to compare each patch that overlaps the coin with patches at the same position on good coins showing the same face. The **patch score** is the mean cosine distance to the four closest matches (**k = 4**). The **coin score** is the mean of the three highest patch scores (**m = 3**). This keeps a small defect from getting lost in an average over the whole coin.

##### Example heatmaps

Each heatmap uses its own color scale. The cyan outlines mark the three patches that determine the coin score.

| Dirt on the surface | Partially erased building |
|:---:|:---:|
| [![Heatmap highlighting the dark mark near the lower-right rim](docs/assets/ijepa-heatmap.png)](docs/assets/ijepa-heatmap.png) | [![Heatmap highlighting the faded building to the right of the numeral 1](docs/assets/ijepa-building-heatmap.png)](docs/assets/ijepa-building-heatmap.png) |
| The three patches near the lower-right rim score 0.4892, 0.4412 and 0.4397. Their mean is **0.4567**, well above the threshold of **0.0701**. | The three patches over the faded building score 0.0808, 0.0681 and 0.0661. Their mean is **0.0717**, just above the threshold of **0.0704**. |

| Experiment | F1 | AUROC |
|---|---:|---:|
| [I-JEPA patch kNN](experiments/ijepa_patch_knn.py) | 83.90% | 95.39% |

#### PatchCore

[PatchCore](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf#page=5) detects defects by comparing **local patches** of a coin with patches from good coins. In both experiments, we use a frozen, pretrained **ResNet-18** encoder and combine features from two intermediate stages (`layer2` and `layer3`) to describe each patch. PatchCore stores representative patch features from good coins in a memory bank and finds the closest match for each patch on a new coin. The weakest match drives the coin’s anomaly score.

The coins in CoinDefect6k were photographed at different angles, and the [original benchmark](https://github.com/sbobek/coindefect6k/blob/main/coindefect6k_dataset_benchmark_anomalib.ipynb) preserves those angles. The same engraving can therefore appear upright on one coin and sideways on another. If the memory bank lacks a close match at that angle, PatchCore may flag an intact engraving as defective.

Our solution is to **align coins before extracting patches**. We rotate each coin to match a template for its face, both when building the memory bank and when inspecting new coins. We tested this change against the unaligned baseline with all other settings fixed.

| Experiment | F1 | AUROC |
|---|---:|---:|
| [PatchCore without rotation](experiments/patchcore.py) ([baseline](https://github.com/sbobek/coindefect6k/blob/main/coindefect6k_results_summary.ipynb)) | 81.90% | 91.09% |
| [PatchCore with rotation](experiments/patchcore.py) | 90.64% | 96.29% |

### Supervised classification

#### I-JEPA linear probe

A **linear probe** tests how well I-JEPA’s pretrained features distinguish good coins from defective ones. We keep the encoder frozen and train a linear classifier on labeled coins. The classifier learns a weight for each feature and adds a bias to their weighted sum to produce a single defect score.

Following [Assran et al. (2023, Appendix A.2, “Downstream Tasks”)](https://arxiv.org/pdf/2301.08243#page=12), we compare four linear probe configurations. For each coin, we use either the **1,280-dimensional feature vector** from I-JEPA’s final block or the **5,120-dimensional vector** formed by joining the vectors from its last four blocks. We test each representation with and without batch normalization (BatchNorm) before the linear classifier.

We keep each coin in its photographed orientation and [train all four probes](experiments/ijepa_linear_probe.py) on the same folds. In each round, we train for 40 epochs on 704 labeled images and score the 176 held-out images. BatchNorm uses the current batch of 32 coins to normalize each feature during training and uses running statistics during validation.

For F1, we classify a coin as **defective** when the probe’s estimated probability of a defect exceeds 50% and **good** otherwise. AUROC uses the raw scores across all thresholds.

| Experiment | F1 | AUROC |
|---|---:|---:|
| [Final block without BatchNorm](experiments/ijepa_linear_probe.py) | 79.39% | 90.86% |
| [Final block with BatchNorm](experiments/ijepa_linear_probe.py) | 87.50% | 96.15% |
| [Last four blocks without BatchNorm](experiments/ijepa_linear_probe.py) | 64.48% | 84.70% |
| [Last four blocks with BatchNorm](experiments/ijepa_linear_probe.py) | 89.72% | 96.74% |

The last four blocks with BatchNorm gave the highest F1 and AUROC. Without BatchNorm, the final block alone performed better on both metrics.

[Data guide](docs/data.md) · [Evaluation guide](docs/evaluation.md) · [Five-fold split](processed_data/supervised_5fold.csv) · [DINO benchmark archive](archive/dino/benchmark/run_experiment.ipynb)

## Setup

Use Python 3.12 and run commands from the repository root. Download the [two public archives](https://zenodo.org/records/18773634) and set `DATA` to the directory containing `dataset_public_manufacturing_defects/` and `dataset_public_circulation_quality/`. This repository includes our five-fold split.

```sh
python -m pip install -r requirements.txt
export DATA="/path/to/coin-data"
git submodule update --init vendor/ijepa  # Git checkouts only
```

Put the [I-JEPA weights](https://dl.fbaipublicfiles.com/ijepa/IN1K-vit.h.14-300e.pth.tar) and [ResNet-18 weights](https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-rsb-weights/resnet18_a1_0-d63eafa0.pth) in `pretrained/` with their original filenames, or pass `--checkpoint PATH` to either kNN script or the probe. PatchCore loads its own ResNet-18 weights through `timm`.

## Run an experiment

```sh
# PatchCore (unsupervised)
python -m pip install 'anomalib[core]==2.0.0' 'openvino==2025.4.1' 'timm==1.0.32' 'numpy<2' 'opencv-python<4.12'
python -m experiments.patchcore --dataset-root "$DATA" --coreset-device cpu --no-rotation
python -m experiments.patchcore --dataset-root "$DATA" --coreset-device cpu

# I-JEPA patch kNN (unsupervised)
python -m experiments.ijepa_patch_knn --dataset-root "$DATA"

# ResNet-18 whole-coin kNN (unsupervised)
python -m experiments.resnet18_global_knn --dataset-root "$DATA"

# Compare all four I-JEPA linear probes (supervised)
python -m experiments.ijepa_linear_probe --dataset-root "$DATA" --compare
```

All four experiments use [`prepare()`](docs/data.md#load-and-cache-images) to cache images at the required size and orientation. The two kNN detectors share the same aligned inputs. Allow about 8 GB for the kNN cache.

Each run saves predictions, metrics and a confusion matrix under `.coin-cache/<experiment>/`. Use `--output-dir` to keep a report outside the cache. Keep the full dataset, weights and caches out of Git.

For PatchCore, the saved report uses a single validation threshold. With the default settings, the script also prints the five-fold F1 and AUROC reported above.

```sh
# After both kNN runs, compare their errors and reproduce the two I-JEPA heatmaps.
python -m evaluation.evaluation compare
python -m evaluation.evaluation heatmap --index 0   # Dirt on the surface
python -m evaluation.evaluation heatmap --index 85  # Partially erased building
```
