"""Compare the five DINO runs with published or locally reproduced I-JEPA results."""
import argparse
import json
from pathlib import Path

import numpy as np

from coin_data.cache import DEFAULT_CACHE
from coin_data.dataset import development_rows, read_csv, write_csv
from evaluation.calibration import cross_fit
from evaluation.evaluation import metrics, probe_predictions

REFERENCE = Path(__file__).resolve().parents[1] / "configs" / "ijepa_reference.csv"


def score_run(folder, expected, *, probe=None):
    """Verify the split and reconstruct held-out decisions from the raw scores."""
    rows = read_csv(folder / "predictions.csv")
    actual_split = {r["image_id"]: (int(r["actual"]), int(r["fold"]), r["category"]) for r in rows}
    if len(rows) != len(expected) or actual_split != expected:
        raise ValueError(f"Image IDs, labels, categories or folds differ in {folder}")
    y = np.array([int(r["actual"]) for r in rows])
    column = "anomaly_score" if probe is None else "logit"
    scores = np.array([float(r[column]) for r in rows])
    if not np.isfinite(scores).all():
        raise ValueError(f"Non-finite scores in {folder}")
    if probe is None:
        report = json.loads((folder / "results.json").read_text())
        info = json.loads((folder / "features.json").read_text())
        if info["n_reference"] != 4243 or info.get("normalization", "shared") != "shared":
            raise ValueError(f"Expected 4,243 references and shared normalization in {folder}")
        if (report["k"], report["m"]) != (4, 3):
            raise ValueError(f"Expected k=4 and m=3 in {folder}")
        folds = [int(r["fold"]) for r in rows]
        predicted, thresholds = cross_fit(y, scores, folds)
        if not np.array_equal(thresholds, [float(r["threshold"]) for r in rows]):
            raise ValueError(f"Incorrect cross-fitted cutoffs in {folder}")
    else:
        meta = json.loads((folder / "metadata.json").read_text())
        settings = dict(epochs=40, batch_size=32, learning_rate=0.01, seed=42,
                        momentum=0.0, l2_strength=1 / 704, mode=f"fixed_{probe}",
                        preprocessing_version="masked-rgb-v1")
        if any(meta[key] != value for key, value in settings.items()):
            raise ValueError(f"Unexpected training settings in {folder}")
        if meta.get("normalization", "shared") != "shared":
            raise ValueError(f"Expected shared normalization in {folder}")
        predicted = probe_predictions(scores)
    if not np.array_equal(predicted, [int(r["predicted"]) for r in rows]):
        raise ValueError(f"Incorrect held-out predictions in {folder}")
    return metrics(y, predicted, scores)


def local_results(cache, encoder):
    """Use relative block positions so block 12 is paired with block 32."""
    expected = {r["image_id"]: (r["actual"], r["fold"], r["category"]) for r in development_rows()}
    layer = "layer12" if encoder == "dino" else "layer32"
    base = cache / f"{encoder}_linear_probe" / "comparison_40"
    results = {}
    for name, subdir in [("final", layer), ("final_bn", layer + "_bn"),
                         ("last4", "last4"), ("last4_bn", "last4_bn")]:
        results[name] = score_run(base / subdir, expected, probe=subdir)
    results["patch_knn"] = score_run(cache / f"{encoder}_patch_knn", expected)
    return results


def compare(cache_dir, output, *, ijepa_cache_dir=None):
    """Check every DINO prediction and save a compact comparison in percentage points."""
    dino = local_results(cache_dir, "dino")
    if ijepa_cache_dir:
        reference = local_results(ijepa_cache_dir, "ijepa")
        source = "local"
    else:
        reference = {r["experiment"]: r for r in read_csv(REFERENCE)}
        source = "published-860d23a"

    rows = []
    for name, result in dino.items():
        row = dict(experiment=name, ijepa_source=source)
        for key in ("f1", "auroc"):
            baseline = float(reference[name][key])
            row["dino_" + key] = result[key]
            row["ijepa_" + key] = baseline
            row["delta_" + key + "_pp"] = 100 * (result[key] - baseline)
        for key in ("recall", "false_positive_rate", "tn", "fp", "fn", "tp"):
            row["dino_" + key] = result[key]
        rows.append(row)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE, help="Root of the DINO reports")
    parser.add_argument("--ijepa-cache-dir", type=Path, help="Read local I-JEPA predictions instead of published scores")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    output = args.output or args.cache_dir / "encoder_comparison.csv"
    rows = compare(args.cache_dir, output, ijepa_cache_dir=args.ijepa_cache_dir)
    print(f"I-JEPA source: {rows[0]['ijepa_source']}")
    print("Experiment        DINO F1  I-JEPA F1  DINO AUROC  I-JEPA AUROC")
    for row in rows:
        print(f"{row['experiment']:<16} {row['dino_f1']:8.2%} {row['ijepa_f1']:10.2%}"
              f" {row['dino_auroc']:11.2%} {row['ijepa_auroc']:13.2%}")


if __name__ == "__main__":
    main()
