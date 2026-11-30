# Coin Defect

This experiment classifies coin photographs as **good** (`0`) or **defective** (`1`) using a pretrained I-JEPA image encoder. It compares two choices of encoder features and two PyTorch classifier heads on the same five folds (four configurations in total).

## Five-fold validation results

All four PyTorch configurations were run on the same 880 coins. Each panel pools the held-out predictions from five independently trained heads.

| Encoder features | Head | Correct / 880 | Validation accuracy | Missed defects | Good coins flagged |
|---|---|---:|---:|---:|---:|
| Layer 32 | Linear | 784 / 880 | 89.1% | 75 | 21 |
| Layer 32 | BatchNorm + Linear | 799 / 880 | 90.8% | 57 | 24 |
| Last four layers | Linear | 801 / 880 | 91.0% | 58 | 21 |
| Last four layers | BatchNorm + Linear | 804 / 880 | 91.4% | 53 | 23 |

![Five-fold validation confusion matrices for all four PyTorch configurations](results/ijepa_linear_probe/confusion_matrices.png)

## Data split

`prepare_data.py` has already pooled the production and circulation datasets and created three CSV files. It reserves the original good training images for self-supervised learning. It splits the original test images evenly between supervised development and final testing, preserving the proportions of the good and defect categories as closely as possible.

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

For the full-batch coin experiment, each new head computes its normalization statistics once using its 704 training coins. It uses these fixed statistics during optimization and validation. The scale and shift are trainable. Appendix A.2 specifies the order of the layers and does not detail these implementation settings.

## Five-fold validation

1. Hold out one of the five groups of 176 coins in `supervised_5fold.csv`.
2. For each configuration, train a fresh probe on the other 704 coins and classify the 176 held-out coins.
3. Rotate the held-out group until each coin has one held-out prediction from each configuration.

The PyTorch run writes **one figure with four confusion matrices**. The top row shows the plain head and the bottom row shows BatchNorm + Linear. Layer 32 is on the left and the last four layers are on the right. Each panel uses all 880 held-out predictions and the same class order:

| Actual class | Predicted good | Predicted defective |
|---|---|---|
| Good | Good coins correctly classified | Good coins flagged as defective |
| Defective | Defective coins missed | Defective coins correctly detected |

Each cell shows a coin count. The diagonal counts are the correct predictions. Their sum divided by 880 is the validation accuracy shown in each matrix title. The experiment ends after saving the figure.

## Running the experiment

Use Python 3.12 with the packages in `requirements-ijepa.txt`. Run from the project root with the existing fold CSV and [Meta's original ImageNet-1K ViT-H/14 checkpoint](https://dl.fbaipublicfiles.com/ijepa/IN1K-vit.h.14-300e.pth.tar). The loader selects the `target_encoder` weights from this checkpoint.

```bash
python -m pip install -r requirements-ijepa.txt
python experiments/run_linear_probe.py \
  --manifest processed_data/supervised_5fold.csv \
  --checkpoint pretrained/IN1K-vit.h.14-300e.pth.tar
```

Place the two image folders, `dataset_public_manufacturing_defects/` and `dataset_public_circulation_quality/`, in the repository root alongside `processed_data/`. The included validation CSV references the photos relative to the CSV directory. Each whole photograph is resized to 224 × 224 pixels, converted to RGB, and normalized with a mean and standard deviation of 0.5 per channel. Feature extraction runs once for all five folds. Layers 29–31 use their block outputs, and layer 32 uses the encoder's final output after its pretrained layer normalization. The resulting vectors have 1,280 and 5,120 features for the two classifiers.

Each fold starts with zero weights and bias in the linear layer. The BatchNorm scale starts at one and its shift at zero. Both heads use full-batch L-BFGS and mean binary cross-entropy (`BCEWithLogitsLoss`). L2 regularization (`C=1.0`) applies to the linear weights and, when present, the BatchNorm scale. Biases and shifts are unpenalized. A positive output predicts defective (`1`), and any other output predicts good (`0`). The probe fits on CPU in float64. PyTorch counts held-out labels and predictions to form each confusion matrix.

## Repository layout

```text
CoinDefect/
├── README.md                          # Experiment plan and repository guide
├── prepare_data.py                    # Creates the three data splits
├── processed_data/
│   ├── ssl_train.csv                  # Good coins reserved for self-supervised training
│   ├── supervised_5fold.csv           # Image paths, labels, and fold assignments
│   └── final_test.csv                 # Reserved final test set
├── configs/
│   └── ijepa_linear_probe.yaml        # Checkpoint, input CSV, device, batch size, and probe settings
├── experiments/
│   ├── ijepa_features.py              # Loads the frozen target weights and pools patch features
│   └── run_linear_probe.py            # Reads the folds, fits all four probes, and draws the matrices
├── requirements-ijepa.txt             # Python packages used by the experiment
└── results/
    └── ijepa_linear_probe/
        └── confusion_matrices.png     # Sole experiment output
```
