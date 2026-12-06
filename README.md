# Coin defect detection

This repository compares methods for classifying manufacturing and circulation coin photographs as good or defective. Each method has its own folder. The methods share the same 880 labeled images and five validation folds.

## Methods

| Method | Validation result |
|---|---|
| [Frozen I-JEPA linear probe](JEPA/README.md) | The results figure shows original images, transformed images and simple voting at 40 epochs. Voting classified 831 of 880 development coins correctly (94.4%) using frozen last-four-block features and BatchNorm + linear heads. |

## Shared data

The [fold assignments](processed_data/supervised_5fold.csv) identify each image, its label, and its validation fold. To use the CSV, place the `dataset_public_manufacturing_defects/` and `dataset_public_circulation_quality/` image folders at the repository root. The [split script](prepare_data.py) documents how the datasets were partitioned. The final test set is reserved for evaluation after method selection.
