# Evaluating predictions

[`evaluate(actual, predicted, scores)`](../evaluation/evaluation.py) takes three lists in the same order. The experiment supplies the true labels, its predicted labels and its raw scores. The evaluator measures the decisions exactly as given.

Use `0` for the negative class and `1` for the positive class. For coins, these mean good and defective. Higher scores should indicate a more likely positive. Run the examples from the repository root.

## Evaluation and visualization

This example works with ten predictions from any binary classifier. You can run it without a dataset, trained model or fold assignments.

```python
from evaluation.evaluation import evaluate, save_confusion_matrix

actual = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
predicted = [0, 0, 0, 1, 0, 1, 1, 1, 0, 1]
scores = [0.10, 0.40, 0.20, 0.80, 0.30, 0.70, 0.50, 0.90, 0.20, 0.60]

report = evaluate(actual, predicted, scores)
print(report["f1"], report["auroc"])  # 0.8 0.96
save_confusion_matrix(report, "confusion_matrix.png", labels=("Good", "Defective"))
```

**F1** uses the predicted labels. **AUROC** uses the raw scores to measure how often a positive ranks above a negative. Changing the predictions while keeping the same scores can change F1 while AUROC stays fixed.

Rows of the confusion matrix show actual classes and columns show predictions. Here the classifier flagged one good coin and missed one defective coin.

| Actual class | Predicted good | Predicted defective |
|---|---:|---:|
| Good | 4 | 1 |
| Defective | 1 | 4 |

## Calibration

If you only have scores, choose a decision rule before calling `evaluate()`. An unsupervised detector can learn from good coins alone, but choosing a threshold that maximizes F1 requires labeled examples of both classes.

### Set a cutoff for future coins

[`fit_threshold()`](../evaluation/calibration.py) tries each distinct score as a cutoff. It selects the one with the highest F1, taking the higher cutoff in a tie. The experiment decides how to apply it.

```python
from evaluation.calibration import fit_threshold

cutoff = fit_threshold(actual, scores)  # 0.40
new_score = 0.45
prediction = int(new_score >= cutoff)   # 1
```

At 0.40 we catch all five defects and flag one good coin (F1 = 0.91). At 0.60 we avoid that false alarm but miss one defect (F1 = 0.89). Using those same ten coins to choose the cutoff and report performance can give an optimistic estimate.

### Evaluate on held-out folds

For the [five-fold split](data.md#load-the-split), `fit_fold_thresholds()` returns one cutoff per coin. Each cutoff uses only the labels and scores from the other four folds. Supply scores from a model that did not train on the coin being evaluated.

```python
from evaluation.calibration import fit_fold_thresholds

folds = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
cutoffs = fit_fold_thresholds(actual, scores, folds)
decisions = [int(score >= cutoff) for score, cutoff in zip(scores, cutoffs)]
report = evaluate(actual, decisions, scores)
print(report["f1"], report["auroc"])  # 0.8 0.96
```

Fold 0 gets a cutoff of 0.60. The defective coin scoring 0.40 is missed, which explains the bottom-left cell in the example above.

## Saved experiment reports

`evaluate()` returns a dictionary. The [experiment scripts](experiments.md) pass completed predictions to [`save_report()`](../experiments/utils/reporting.py), which uses the same metrics and writes `results.json`, `predictions.csv` and `confusion_matrix.png`. Fold summaries and breakdowns by defect category, date and camera also belong to the experiment reports.
