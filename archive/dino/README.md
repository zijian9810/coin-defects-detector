# DINO experiment archive

## DINOv1 benchmark

The [benchmark notebook](benchmark/run_experiment.ipynb) compares four linear probes and patch kNN on frozen ViT-B/16 features. It includes the [pooled metrics](benchmark/pooled_metrics.csv) and [per-fold metrics](benchmark/fold_metrics.csv). See the [run instructions](../../docs/experiments.md#dinov1) to reproduce these results.

For the current comparison of original and corrected inputs across models, open [Illumination correction](../../results/illumination_correction/run_experiment.ipynb).

## Original DINO voting experiment

The [executed notebook](results/run_experiment.ipynb) preserves the original five-fold results on 880 development images. It combines two frozen ViT-B/16 probes by averaging probabilities from photographs and aligned grayscale differences. The [confusion matrices](results/dino_sgd/confusion_matrices.png) show both probes and their vote.

The archive keeps the previous settings and saved outputs. Paths have been adjusted for this folder. The [original revision](https://github.com/zijian9810/coin-defects-detector/tree/c1d41d0513f01d85ddd524690e406fe274d29588/DINO) is available for comparison.

### Reproduce the voting experiment

Start at the repository root with the two original dataset folders, the repository dependencies and the checkpoint at `pretrained/dino_vitbase16_pretrain.pth`. Use a fresh kernel for this notebook. Set `RUN_PREPROCESSING = True` on first use, or run the following commands.

```sh
python archive/dino/experiments/preprocess_coins.py
python archive/dino/experiments/run_linear_probe.py --variant original
python archive/dino/experiments/run_linear_probe.py --variant transformed
python archive/dino/experiments/evaluate_voting.py
```

The legacy preprocessing script generates difference images for every split. Only the development folds supply classification results. This archive keeps its local data, features and run records in `archive/dino/data/`, `archive/dino/cache/` and `archive/dino/runs/`. Rerunning the vote updates the archived confusion figure. The newer experiments use their own cache.
