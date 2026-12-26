"""Compare paired held-out predictions without fitting new models or cutoffs."""
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay, roc_auc_score, roc_curve

from coin_data.dataset import MANIFEST, MANUFACTURING, development_rows
from evaluation.evaluation import metrics
from experiments.illumination_correction import CONDITIONS, MODELS, PROBES, REGIONS, run_dir

COLUMNS = {
    "auroc": "AUROC", "average_precision": "AP", "f1": "F1", "recall": "TPR",
    "false_positive_rate": "FPR", "tpr_at_05": "TPR @ 5% FPR",
}


def read_predictions(output, *, model=None, region="coin", manifest=MANIFEST):
    """Check image IDs, labels and folds for one model or all models."""
    expected = pd.DataFrame(development_rows(manifest)).set_index("image_id")
    frames = []
    models = MODELS if model is None else {model: MODELS[model]}
    for key, name in models.items():
        score = "logit" if key in PROBES else "anomaly_score"
        for condition in CONDITIONS:
            path = run_dir(output, key, condition, region=region) / "predictions.csv"
            frame = pd.read_csv(path, float_precision="round_trip").set_index("image_id", verify_integrity=True)
            if len(frame) != len(expected) or not frame.loc[expected.index, expected.columns].equals(expected):
                raise ValueError(f"Development split mismatch in {path}")
            frame = frame.loc[expected.index].rename(columns={score: "score"})
            if not np.isfinite(frame.score).all() or not frame.predicted.isin([0, 1]).all():
                raise ValueError(f"Invalid predictions in {path}")
            frame["model"], frame["condition"] = name, condition
            frames.append(frame.reset_index())
    data = pd.concat(frames, ignore_index=True)
    production = data.image_id.str.startswith(MANUFACTURING + "/")
    data["source"] = np.where(production, "Manufacturing", "Circulation")
    return data


def _groups(data):
    yield "Combined", data
    yield from data.groupby("source", sort=True)


def summarize(data):
    """Use the saved decisions and the continuous scores for each population."""
    rows = []
    for source, subset in _groups(data):
        for (model, condition), group in subset.groupby(["model", "condition"], sort=False):
            stats = metrics(group.actual.to_numpy(), group.predicted.to_numpy(), group.score.to_numpy())
            stats.pop("confusion_matrix")
            fpr, tpr, _ = roc_curve(group.actual, group.score, drop_intermediate=False)
            stats["tpr_at_05"] = tpr[fpr <= 0.05].max()
            rows.append(dict(source=source, model=model, condition=condition, **stats))
    return pd.DataFrame(rows)


def table(summary, source="Combined"):
    """Show percentages while keeping the exported metrics as fractions."""
    part = summary[summary.source == source].set_index(["model", "condition"])
    return (100 * part[list(COLUMNS)]).rename(columns=COLUMNS).round(2)


def region_table(output, model, *, predictions=None, manifest=MANIFEST):
    """Compare three regions for one model, even if the other models have not run."""
    rows = []
    predictions = output if predictions is None else predictions
    for region, label in REGIONS.items():
        data = read_predictions(predictions, model=model, region=region, manifest=manifest)
        for source, group in _groups(data):
            for condition, part in group.groupby("condition", sort=False):
                scores = metrics(part.actual.to_numpy(), part.predicted.to_numpy(), part.score.to_numpy())
                fold_auc = [roc_auc_score(f.actual, f.score) for _, f in part.groupby("fold")]
                mean_auc = np.mean(fold_auc)
                rows.append(dict(source=source, region=label, condition=condition,
                                 auroc=scores["auroc"], mean_fold_auroc=mean_auc,
                                 d_bias=abs(mean_auc - 0.5) if region == "background" else np.nan,
                                 recall=scores["recall"], fpr=scores["false_positive_rate"], f1=scores["f1"]))

    frame = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / f"{model}_region_metrics.csv", index=False)
    table = frame.set_index(["source", "region", "condition"]).sort_index(level="source", sort_remaining=False)
    table.columns = ["AUROC", "Mean fold AUROC", "D_bias (pp)", "TPR", "FPR", "F1"]
    return (100 * table).round(2).fillna("")


def probe_comparison(output):
    """Compare all DINO heads on the same regions and conditions, in percent."""
    rows = []
    for key in PROBES:
        frame = pd.read_csv(output / f"{key}_region_metrics.csv")
        both = frame[frame.source == "Combined"].set_index(["region", "condition"])
        for region in REGIONS.values():
            scores = both.loc[region, ["auroc", "mean_fold_auroc"]].loc[list(CONDITIONS)]
            rows.append(scores.to_numpy().T.ravel())

    probes = [MODELS[key] for key in PROBES]
    index = pd.MultiIndex.from_product([probes, REGIONS.values()], names=["Probe", "Region"])
    columns = pd.MultiIndex.from_product([["Pooled AUROC", "Mean fold AUROC"], CONDITIONS])
    return (100 * pd.DataFrame(rows, index=index, columns=columns)).round(2)


def _model_axes(fig, rows):
    """Give the four probes and the three detectors separate rows of equal width."""
    groups = [[label for key, label in MODELS.items() if (key in PROBES) == supervised]
              for supervised in (True, False)]
    for panel, names in zip(fig.subfigures(2, 1), groups):
        axes = panel.subplots(rows, len(names), squeeze=False)
        for name, column in zip(names, axes.T):
            yield name, column


def roc_curves(data):
    fig = Figure(figsize=(15, 7.5), layout="constrained")
    for model, (ax,) in _model_axes(fig, 1):
        ax.plot([0, 1], [0, 1], "--", color="#c3cbd3", lw=1)
        for condition, color in zip(CONDITIONS, ["#3e639a", "#b54b24"]):
            group = data[(data.model == model) & (data.condition == condition)]
            fpr, tpr, _ = roc_curve(group.actual, group.score)
            auc = roc_auc_score(group.actual, group.score)
            ax.plot(fpr, tpr, label=f"{condition} ({auc:.3f})", color=color, lw=1.8)
        ax.set(title=model, xlabel="False positive rate", ylabel="True positive rate")
        ax.legend(loc="lower right", frameon=False)
    return fig


def confusion_matrices(data):
    fig = Figure(figsize=(13, 12), layout="constrained")
    for model, axes in _model_axes(fig, 2):
        for ax, condition in zip(axes, CONDITIONS):
            group = data[(data.model == model) & (data.condition == condition)]
            ConfusionMatrixDisplay.from_predictions(
                group.actual, group.predicted, display_labels=["Good", "Defect"],
                ax=ax, cmap="Blues", colorbar=False, values_format="d",
                im_kw={"vmin": 0, "vmax": int((group.actual == 0).sum())},
            )
            ax.set_title(f"{model}\n{condition}", fontsize=10)
    return fig


def _auc_interval(group, repeats, seed):
    """Resample the same positive and negative IDs for both conditions."""
    scores = group.pivot(index=["image_id", "actual"], columns="condition", values="score")
    original, corrected = scores[list(CONDITIONS)].to_numpy().T
    labels = scores.index.get_level_values("actual").to_numpy()
    positive, negative = (np.flatnonzero(labels == i) for i in (1, 0))
    rng = np.random.default_rng(seed)
    changes = np.empty(repeats)
    for i in range(repeats):
        take = np.r_[rng.choice(positive, len(positive)), rng.choice(negative, len(negative))]
        changes[i] = (roc_auc_score(labels[take], corrected[take])
                      - roc_auc_score(labels[take], original[take]))
    return np.quantile(changes, [0.025, 0.975])


def paired_changes(data, summary, *, repeats=2000, seed=42):
    """Quadratic minus Original in percentage points, conditional on the saved scores."""
    lookup = summary.set_index(["source", "model", "condition"])
    rows = []
    for source, subset in _groups(data):
        for model, group in subset.groupby("model", sort=False):
            original, corrected = CONDITIONS
            delta = lookup.loc[(source, model, corrected), :] - lookup.loc[(source, model, original), :]
            low, high = _auc_interval(group, repeats, seed)
            rows.append(dict(source=source, model=model, delta_auroc=delta.auroc,
                             ci_low=low, ci_high=high, delta_f1=delta.f1,
                             delta_tpr=delta.recall, delta_fpr=delta.false_positive_rate))
    changes = pd.DataFrame(rows).set_index(["source", "model"])
    return 100 * changes
