# Original DINO voting experiment

The [executed notebook](results/run_experiment.ipynb) preserves the original five-fold results on 880 development images. It combines two frozen ViT-B/16 probes by averaging probabilities from photographs and aligned grayscale differences. The [confusion matrices](results/dino_sgd/confusion_matrices.png) show both probes and their vote.

The archive keeps the previous settings and saved outputs. Paths have been adjusted for this folder. The [original revision](https://github.com/zijian9810/coin-defects-detector/tree/c1d41d0513f01d85ddd524690e406fe274d29588/DINO) is available for comparison.

## Reproduce the previous run

Start at the repository root with the two original dataset folders, the repository dependencies and the checkpoint at `DINO/pretrained/dino_vitbase16_pretrain.pth`. Use a fresh kernel for this notebook. Set `RUN_PREPROCESSING = True` on first use, or run the following commands.

```sh
python DINO/archive/experiments/preprocess_coins.py
python DINO/archive/experiments/run_linear_probe.py --variant original
python DINO/archive/experiments/run_linear_probe.py --variant transformed
python DINO/archive/experiments/evaluate_voting.py
```

The legacy preprocessing script generates difference images for every split. Only the development folds supply classification results. The original local directories `DINO/data/`, `DINO/cache/` and `DINO/runs/` are reused. Rerunning the vote updates the archived confusion figure. The newer experiments use their own cache.
