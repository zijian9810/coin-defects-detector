# Evaluating coin predictions

Use [`calibration.py`](../evaluation/calibration.py) to choose a defect threshold from labeled scores. If your classifier already predicts good or defective, skip this step. In either case, [`evaluation.py`](../evaluation/evaluation.py) computes F1 and AUROC and plots the confusion matrix.

Run the examples in order from the repository root. These ten sample scores work without images or model files. Keep labels and scores in the same order, with `0` for good and `1` for defective. Higher scores should indicate a more likely defect. If your model gives higher scores to good coins, negate its scores before calibration and evaluation.

```python
actual = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
scores = [0.10, 0.40, 0.20, 0.80, 0.30, 0.70, 0.50, 0.90, 0.20, 0.60]
folds = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
```

## Calibration

An unsupervised detector can learn from good coins alone. Choosing a threshold that maximizes F1 requires labeled examples of both good and defective coins.

[`fit_threshold`](../evaluation/calibration.py) tries each distinct score as a cutoff. A coin is defective when its score is **greater than or equal to** the cutoff. The function chooses the cutoff with the highest F1 for defective coins and takes the higher cutoff in a tie.

```python
from evaluation.calibration import fit_threshold

threshold = fit_threshold(actual, scores)  # 0.40
```

At 0.40 we catch all five defects and flag one good coin (F1 = 0.91). Raising the cutoff to 0.60 removes that false alarm but misses one defect (F1 = 0.89).

For a **new coin**, use `int(score >= threshold)` to predict its label. For the **development coins**, estimating F1 with the same labels used to choose the cutoff can give an optimistic result.

Use [`cross_fit`](../evaluation/calibration.py) to evaluate on five folds numbered 0 through 4. It chooses a threshold on four folds and applies it to the fifth, repeating until every coin has one held-out prediction.

```python
from evaluation.calibration import cross_fit

predicted, thresholds = cross_fit(actual, scores, folds)
```

For example, fold 0 gets a threshold of 0.60 because its two coins were excluded from calibration. The defect scoring 0.40 is therefore missed. Each entry in `thresholds` gives the cutoff used for the corresponding coin.

## Evaluation and visualization

Pass the true labels, predicted labels and raw scores to `metrics()`. Each prediction should come from a model that did not train on that coin. Use the same report to draw the confusion matrix.

```python
from evaluation.evaluation import metrics, save_confusion_matrix

report = metrics(actual, predicted, scores)
print(report["f1"], report["auroc"])  # 0.8 0.96
save_confusion_matrix(report, "confusion_matrix.png")
```

**F1** reflects both false alarms and missed defects across all held-out predictions. **AUROC** measures how well the raw scores rank defective coins above good ones. Changing only the threshold leaves AUROC unchanged.

The confusion matrix shows how the model made its two mistakes. It flagged one good coin as defective (top right) and missed one defective coin (bottom left).

| Actual class | Predicted good | Predicted defective |
|---|---:|---:|
| Good | 4 | 1 |
| Defective | 1 | 4 |

### Save a complete report

For scores that need calibration, `evaluate()` handles the full workflow in one call. Give it one row per coin. It saves the five-fold predictions, thresholds, metrics and confusion matrix in the directory you choose.

```python
from evaluation.evaluation import evaluate

rows = [
    {"actual": label, "anomaly_score": score, "fold": fold}
    for label, score, fold in zip(actual, scores, folds)
]
report = evaluate(rows, ".coin-cache/example", method="Example detector")
```
