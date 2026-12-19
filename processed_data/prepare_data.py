"""Keep good training coins and split test coins equally into development and final test."""
import argparse
import sys
from pathlib import Path

from sklearn.model_selection import StratifiedKFold, train_test_split

OUTPUT = Path(__file__).resolve().parent
if __name__ == "__main__" and not __package__:
    # Allow direct execution from the processed_data folder.
    sys.path.insert(0, str(OUTPUT.parent))

from coin_data.dataset import FAMILIES, coin_files, write_csv

SEED = 42


def prepare(production_folder, circulation_folder, output=OUTPUT):
    training, pool = [], []
    for source, folder in [("production", production_folder), ("circulation", circulation_folder)]:
        root = Path(folder).expanduser().resolve()
        for split, label in [("train", "good"), ("test", "good"), ("test", "bad")]:
            rows = training if split == "train" else pool
            for image in coin_files(root / split / label):
                # Original filename: source__defect_category__camera_and_timestamp.tif
                category = "good" if label == "good" else image.stem.split("__")[1]
                rows.append(dict(path=str(image), source=source, original_split=split,
                                 label=int(label == "bad"), category=category))

    # Keep the same mix of defect categories in both halves and in each fold.
    development, test = train_test_split(
        pool, test_size=0.5, stratify=[r["category"] for r in pool], random_state=SEED,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    categories = [row["category"] for row in development]
    for fold, (_, held) in enumerate(cv.split(development, categories)):
        for i in held:
            development[i]["fold"] = fold

    output = Path(output)
    splits = {
        output / "ssl_train.csv": training,
        output / "supervised_5fold.csv": development,
        output / "final_test.csv": test,
    }
    for path in splits:
        if path.exists():
            raise FileExistsError(f"{path} already exists. Choose a different --output-dir.")
    output.mkdir(parents=True, exist_ok=True)
    for path, rows in splits.items():
        write_csv(path, rows, lineterminator="\n")
    print(f"Training {len(training)}, development {len(development)}, test {len(test)}")
    print(f"Output: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=OUTPUT, help="New directory for the split files")
    args = parser.parse_args()
    production, circulation = FAMILIES
    prepare(args.dataset_root / production, args.dataset_root / circulation, args.output_dir)
