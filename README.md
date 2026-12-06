# Coin defect detection

This repository compares methods for classifying manufacturing and circulation coin photographs as good or defective. Each method has its own folder. The methods share the same 880 labeled images and five validation folds.

## Methods

| Method | Validation result |
|---|---|
| [Frozen I-JEPA linear probe](JEPA/README.md) | The best SGD setting classified 806 of 880 development coins correctly (91.6%) using the last four encoder layers, BatchNorm, a learning rate of 0.01, and 20 epochs. |

## Shared data

The [fold assignments](processed_data/supervised_5fold.csv) identify each image, its label, and its validation fold. To use the CSV, place the `dataset_public_manufacturing_defects/` and `dataset_public_circulation_quality/` image folders at the repository root. The [split script](prepare_data.py) documents how the datasets were partitioned. The final test set is reserved for evaluation after method selection.

The [JEPA comparison](JEPA/README.md#original-versus-transformed-images-with-40-epoch-voting) includes transformed-image probes at 20/40 epochs, an original-image probe at 40 epochs, and simple voting between the two 40-epoch probes.
