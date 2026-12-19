# I-JEPA linear probes

Following [Appendix A.2 of the I-JEPA paper (Assran et al., 2023)](https://arxiv.org/pdf/2301.08243#page=12), we compared features from the final block and the last four blocks, each with and without BatchNorm. The [four-probe comparison](../../README.md#i-jepa-linear-probe) reports F1 and AUROC for each configuration on the same 880 development images. [Download the scores](comparison.csv).

The default probe uses the last four blocks with BatchNorm. It caught **301 of 349 defects** and flagged **21 of 531 good coins**. Its held-out defect F1 was **89.72%** and AUROC was **96.74%**. Of the 48 missed defects, 34 were in the damaged category.

[Metrics by fold](results.json) · [Errors by category and capture date](breakdowns.csv)

![Confusion matrix for the masked I-JEPA linear probe](confusion_matrix.png)

## How the probe works

1. Apply EXIF orientation, set the background to black and resize to 224 × 224 RGB. The coin keeps its photographed rotation.
2. Extract a 1,280-dimensional vector per coin from each of I-JEPA’s last four blocks. Use the final block’s vector alone or join all four into a 5,120-dimensional vector.
3. Train a linear classifier for 40 epochs on the 704 training images in each round. For the two probes with BatchNorm, normalize each feature using the mean and variance of the current mini-batch of 32 images. Learn the scale and offset alongside the classifier. For validation, use the running mean and variance accumulated during training on that fold.
4. For each held-out image, the classifier produces a raw score called a *logit*. The [sigmoid function](https://docs.pytorch.org/docs/main/generated/torch.nn.BCEWithLogitsLoss.html) maps this score to an estimated defect probability. A logit of zero corresponds to 50%, so our [decision rule](../../evaluation/evaluation.py) of `logit > 0` flags a coin only when that probability exceeds 50%. We pool the predictions across all five folds for F1 and use the raw logits for AUROC.

All four probes used the same frozen features extracted on CPU in batches of four. Training used SGD with batch size 32, learning rate 0.01, zero optimizer momentum, L2 coefficient 1/704 and seed 42. BatchNorm used PyTorch’s default momentum of 0.1 for its running statistics. The final test set remains held out.

The [run instructions](../../README.md#run-an-experiment) use `--compare` to save the four reports and `comparison.csv` under `results/ijepa_linear_probe/local/comparison_40/`. Omit `--compare` to run only the default probe under `results/ijepa_linear_probe/local/masked_rgb_40/`. Use a new `--feature-cache` path if the photos or weights change.

## Earlier run with the photographed background

The [earlier probe](original_rgb_40.png) caught 299 defects and raised 20 false alarms for **89.52% F1**. That run kept the photographed background and used fixed normalization statistics for each fold. Because both the background and normalization changed, the difference in F1 cannot be attributed to masking alone.
