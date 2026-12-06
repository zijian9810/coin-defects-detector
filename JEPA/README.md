# Frozen I-JEPA coin classifier

This experiment classifies coin photographs as **good** (`0`) or **defective** (`1`) using a pretrained I-JEPA image encoder. It compares two choices of encoder features and two PyTorch classifier heads on the same five folds (four configurations in total).

## Original versus transformed images, with 40-epoch voting

These runs use the **original pretrained, frozen ViT-H/14 target encoder**. “Last four” means concatenating patch-mean features from blocks 29–32 (5,120 coordinates); none of those blocks are unfrozen. The head is BatchNorm + linear, trained from scratch for the specified number of epochs at learning rate **0.01**. BatchNorm statistics are measured once using only each fold's 704 training coins; its affine parameters remain trainable. SGD uses batch size 32, momentum 0, L2 coefficient 1/704 and seed 42.

Every row below pools held-out predictions for the same 880 development coins: 531 good and 349 defective. Matrix rows are actual classes and columns predicted classes, ordered **good, defective**.

| Input / method | Epochs per head | True good | False alarms | Missed defects | Detected defects |
|---|---:|---:|---:|---:|---:|
| Transformed | 20 | 494 | 37 | 58 | 291 |
| Transformed | 40 | 512 | 19 | 49 | 300 |
| Original | 40 | 511 | 20 | 50 | 299 |
| Simple probability averaging | 40 + 40 | **521** | **10** | **39** | **310** |

The voting confusion matrix is `[[521, 10], [39, 310]]`: false positive rate **1.8832%** and defect recall **88.8252%**. This combines the two **40-epoch** experts. There is no additional voting-model training:

```text
p = (sigmoid(original_logit) + sigmoid(transformed_logit)) / 2
predicted = defective if p > 0.5, otherwise good
```

Each coin's experts were trained on the same other four folds. The evaluator joins by image ID and checks labels, categories, folds, settings, epochs and prediction checksums before averaging. It uses no category weights, calibration or threshold fitting. Individual predictions, metadata, per-fold matrices and defect-category error counts are in [results/coin_comparison](results/coin_comparison). The raw logs are sufficient to reproduce voting without the dataset or encoder checkpoint.

### Exact image transformation

1. Use the 4,243 good **SSL-only** images to construct two reference means (2,176 building side; 2,067 number side). Convert each image to grayscale **before** its bicubic rotation/translation and average in float64, then save float32 means. Face assignments, rotation angles and centers are recomputed locally by correlation against two orientation templates from the SSL split. The generated alignment records are written only to the local preprocessing output directory.
2. For each development/test coin, choose its face and rotation by polar-image correlation against those templates. Center the coin at `(255.5, 255.5)` in a 512×512 image, with black padding. No brightness normalization or geometric scaling is applied here.
3. For signed difference `d = aligned_grayscale_coin − corresponding_mean`, retain both previous display rules:

```text
A = 255                              if abs(d) < 40
A = 255 * (1 - clip(abs(d)^2/1000, 0, 1)) otherwise
B = 0 if d > 25 else 255
output = round(min(A, B))
```

Taking the minimum display intensity makes the result black wherever either rule is black. The nonlinear scale is preserved exactly. With this particular denominator, values at or above 40 already saturate to black, so the resulting image is binary: black for `d <= -40` or `d > 25`, white otherwise. Equality at **+25 is white**; equality at **−40 is black**.

For encoder input, replicate the transformed grayscale image into three RGB channels, bilinearly resize to 224×224, and normalize each channel with mean/std 0.5. Original-image runs use the untouched full RGB photographs through the same resize/normalization. Comparison runs extract float32 features on every device and fit float64 CPU heads. The older grid-search entry point below retains its historical precision behavior.

### Reproduce this comparison

Run from the repository root with the two dataset folders there, or supply their parent directory through `--dataset-root`. The existing `processed_data/supervised_5fold.csv` fixes development membership. Preprocessing discovers SSL images in the original `train/good` folders and assigns the remaining original test images to final test, preserving the earlier three splits. SSL and final-test manifests are generated locally. Preprocessing checks the rebuilt reference-mean checksum and writes generated images locally; it does not modify source photographs.

```bash
git submodule update --init JEPA/vendor/ijepa
python -m pip install -r JEPA/requirements-ijepa.txt
# Place IN1K-vit.h.14-300e.pth.tar in pretrained/ (download link below).
python JEPA/experiments/preprocess_coins.py --dataset-root /path/to/Dataset
python JEPA/experiments/run_linear_probe.py --config JEPA/configs/transformed_20.yaml
python JEPA/experiments/run_linear_probe.py --config JEPA/configs/transformed_40.yaml
python JEPA/experiments/run_linear_probe.py --config JEPA/configs/original_40.yaml --dataset-root /path/to/Dataset
python JEPA/experiments/evaluate_voting.py
```

The fixed-run YAML paths are relative to the repository root. `--manifest`, `--checkpoint`, `--feature-cache` and `--output-dir` override those paths. The first run extracts encoder features; subsequent runs reuse an NPZ cache after verifying ordered coin IDs, labels, folds, input variant and preprocessing version. Delete the relevant cache after changing source image bytes or checkpoint weights. Datasets, generated images, pretrained weights and feature caches are excluded from Git. Cached float32 features can vary slightly across devices or library versions; recorded results used CPU extraction and PyTorch 2.15.0.

To reproduce **only the published voting result**, install NumPy and SciPy and run `python JEPA/experiments/evaluate_voting.py`. It defaults to the committed original/transformed 40-epoch prediction files. Use `--output-dir /tmp/coin-voting` to write the check separately.

The final 880-image test split has **not** been used for training or evaluation. It is transformed using the fixed SSL references but contributes nothing to them. These are development results: preprocessing thresholds and experiment settings were selected after examining development examples/results, so an untouched-test evaluation is still needed to estimate generalization.

Publication checks and software versions are recorded in [verification.json](results/coin_comparison/verification.json).

## SGD tuning results

In the earlier original-image grid search, the best setting used the last four encoder layers, BatchNorm followed by a linear classifier, a learning rate of **0.01**, and **20 epochs**. It classified **806 of 880 coins correctly (91.6%)** across the five development folds. It missed 53 defective coins and flagged 21 good coins as defective. These folds were used to choose the settings.

Each table entry counts correct held-out predictions out of 880. Bold marks the highest count for each classifier. Training and validating all nine settings took about 15 seconds on CPU once the frozen image features were available.

| Learning rate | Epochs | Layer 32 + linear | Layer 32 + BatchNorm + linear | Last four + linear | Last four + BatchNorm + linear |
|---:|---:|---:|---:|---:|---:|
| 0.001 | 5 | 531 | 753 | 569 | 771 |
| 0.001 | 10 | 541 | 764 | 639 | 780 |
| 0.001 | 20 | 600 | 773 | **697** | 788 |
| 0.01 | 5 | 667 | 777 | 527 | 788 |
| 0.01 | 10 | 720 | 774 | 557 | 781 |
| 0.01 | 20 | **733** | 788 | 679 | **806** |
| 0.1 | 5 | 532 | 788 | 500 | 773 |
| 0.1 | 10 | 669 | 754 | 484 | 770 |
| 0.1 | 20 | 705 | **796** | 623 | 794 |

![SGD confusion matrices for the selected settings on all 880 development coins](results/ijepa_sgd/confusion_matrices.png)

## Data split

`prepare_data.py` creates three CSV files locally by pooling the production and circulation datasets. Only the supervised development manifest is included in this repository. It reserves the original good training images for self-supervised learning. It splits the original test images evenly between supervised development and final testing, preserving the proportions of the good and defect categories as closely as possible.

| File | Images | Role |
|---|---:|---|
| `ssl_train.csv` | 4,243 | Good coins reserved for self-supervised training. |
| `supervised_5fold.csv` | 880 | Input to this experiment. Each row identifies an image, its binary label, and its assigned fold. |
| `final_test.csv` | 880 | Held in reserve until the candidate methods have been compared and a method selected. |

To regenerate the splits, the original standalone `prepare_data.py` requires pandas and scikit-learn. The probe reads the supplied CSV directly.

## Classifiers

The I-JEPA ViT-H/14 encoder processes each photograph through 32 successive layers. Each layer produces one feature vector per image patch. The encoder is **frozen**, meaning its pretrained weights stay fixed throughout training. The two configurations follow the feature choices in [Appendix A.2 of the original I-JEPA paper](https://arxiv.org/pdf/2301.08243#page=12).

| Configuration | How the classifier input is formed |
|---|---|
| Layer 32 alone | Average the patch vectors from layer 32 coordinate by coordinate to obtain one vector for the whole coin. |
| Last four layers | Average the patch vectors separately within layers 29, 30, 31, and 32. Join the four resulting vectors end to end, in layer order. |

For each representation, compare the two heads described in Appendix A.2:

- **Linear.** Feed the pooled vector directly into a fully connected layer with one output.
- **BatchNorm + Linear.** Apply PyTorch `BatchNorm1d` to the pooled vector, then pass it to the fully connected layer. For the last-four-layers representation, normalization happens after concatenation. Each feature coordinate gets its own mean and variance, plus a learned scale and shift.

Each BatchNorm head computes its normalization statistics once from the training coins in its fold. It uses those statistics during optimization and validation. The scale and shift are trainable.

## Tuning SGD on all 880 development coins

Each fit uses four of the original folds for training (**704 coins**) and the fifth for validation (**176 coins**). All settings use the same folds. The final test set stays reserved for the selected method.

Mini-batch stochastic gradient descent (SGD) adjusts the classifier weights after each batch. The `optimizer.SGD` section of the YAML specifies its settings.

| Setting | Values | What it controls |
|---|---|---|
| Learning rate | 0.001, 0.01, 0.1 | Step size for weight updates. Each fit uses a constant rate. |
| Epochs | 5, 10, 20 | One epoch visits all 704 training coins once. |
| Classifier batch size | 32 | Each epoch takes 22 updates, one for every batch of 32 coins. |
| Momentum | 0.0 | Each update uses the current batch's gradient alone. |
| L2 coefficient (`λ`) | 1/704 (`0.0014204545454545455`) | Adds `λ/2` times the sum of squared weights to the loss. |
| Shuffle seed | 42 | Makes the shuffled order of the training coins reproducible across fits. |

For each of the four classifiers, compare all nine combinations of learning rate and epoch count. Rotate which fold is held out until every coin has a validation prediction. Select the combination with the most correct predictions over the 880 coins. Ties go to the first combination in configuration order, comparing learning rates first and then epoch counts.

The run writes `JEPA/results/ijepa_sgd/confusion_matrices.png`. The top row shows the plain head and the bottom row shows BatchNorm + Linear. Layer 32 is on the left and the last four layers are on the right.

| Actual class | Predicted good | Predicted defective |
|---|---|---|
| Good | Good coins correctly classified | Good coins flagged as defective |
| Defective | Defective coins missed | Defective coins correctly detected |

Each panel uses its classifier's selected setting. Adding its diagonal counts and dividing by 880 gives the tuning accuracy shown in the title.

## Running the experiment

Run the commands below from the repository root with Python 3.12. The first command fetches the pinned version of Meta's I-JEPA source. The loader creates Meta's `vit_huge` encoder with 14-pixel patches and loads the `target_encoder` weights directly from the [ImageNet-1K ViT-H/14 checkpoint](https://dl.fbaipublicfiles.com/ijepa/IN1K-vit.h.14-300e.pth.tar).

```bash
git submodule update --init JEPA/vendor/ijepa
python -m pip install -r JEPA/requirements-ijepa.txt
python JEPA/experiments/run_linear_probe.py
```

The YAML sets the checkpoint and fold CSV paths. Edit them there if your files are in a different folder. [ijepa_linear_probe.yaml](configs/ijepa_linear_probe.yaml)

Place the two image folders, `dataset_public_manufacturing_defects/` and `dataset_public_circulation_quality/`, in the repository root alongside `processed_data/`. The included validation CSV references the photos relative to the CSV directory. Each whole photograph is resized to 224 × 224 pixels, converted to RGB, and normalized with a mean and standard deviation of 0.5 per channel. Feature extraction runs once for all five folds. Layers 29–31 use their block outputs, and layer 32 uses the encoder's final output after its pretrained layer normalization. The resulting vectors have 1,280 and 5,120 features for the two classifiers.

Each fit starts with zero weights and bias in the linear layer. The BatchNorm scale starts at one and its shift at zero. SGD minimizes mean binary cross-entropy (`BCEWithLogitsLoss`) with the L2 penalty applied to the linear weights and, when present, the BatchNorm scale. A positive output predicts defective (`1`), and any other output predicts good (`0`).

## JEPA folder layout

```text
JEPA/
├── README.md                          # Method, results, and reproduction instructions
├── configs/
│   ├── ijepa_linear_probe.yaml        # Original tuning grid
│   ├── original_40.yaml               # Fixed original-image probe
│   ├── transformed_20.yaml            # Fixed transformed-image probe
│   ├── transformed_40.yaml            # Fixed transformed-image probe
│   └── preprocessing.json             # SSL reference sources and checksum
├── experiments/
│   ├── ijepa_features.py              # Loads the frozen target weights and pools patch features
│   ├── run_linear_probe.py            # Legacy tuning grid and fixed comparison runs
│   ├── preprocess_coins.py            # Grayscale SSL means and difference images
│   └── evaluate_voting.py             # Pair and average the two 40-epoch experts
├── requirements-ijepa.txt             # Python packages used by the experiment
├── results/
│   ├── coin_comparison/               # Prediction CSVs, metadata and results for all four runs
│   └── ijepa_sgd/
│       └── confusion_matrices.png     # Five-fold SGD tuning result
└── vendor/
    └── ijepa/                         # Pinned copy of Meta's upstream repository (Git submodule)
```
