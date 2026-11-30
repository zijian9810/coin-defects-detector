"""Merge both datasets: keep original training images for SSL, split the original
test pool in half, and assign five folds to the supervised half.
Dependencies: pip install pandas scikit-learn
"""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold

# Set these two paths. Each folder must contain train/good, test/good, and test/bad.
PRODUCTION_FOLDER = r"/path/to/production_dataset"
CIRCULATION_FOLDER = r"/path/to/circulation_dataset"

SEED = 42
OUTPUT = Path(__file__).resolve().parent / "processed_data"
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def prepare(production_folder, circulation_folder, output=OUTPUT):
    rows = []
    for source, folder in [("production", production_folder), ("circulation", circulation_folder)]:
        root = Path(folder).expanduser().resolve()
        for split, label in [("train", "good"), ("test", "good"), ("test", "bad")]:
            for image in sorted((root / split / label).rglob("*")):
                if image.suffix.lower() in IMAGE_TYPES:
                    # Original filename: source__defect_category__camera_and_timestamp.tif
                    category = "good" if label == "good" else image.stem.split("__")[1]
                    rows.append(dict(path=str(image), source=source, original_split=split,
                                     label=int(label == "bad"), category=category))
    df = pd.DataFrame(rows)
    ssl = df[df.original_split == "train"].copy()
    pool = df[df.original_split == "test"].copy()
    supervised, test = train_test_split(
        pool, test_size=0.5, stratify=pool.category, random_state=SEED,
    )
    supervised = supervised.reset_index(drop=True)
    supervised["fold"] = -1
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (_, validation_indices) in enumerate(cv.split(supervised, supervised.category)):
        supervised.loc[validation_indices, "fold"] = fold
    # For fold k, validate on fold == k and train on the remaining folds.
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    ssl.to_csv(output / "ssl_train.csv", index=False)
    supervised.to_csv(output / "supervised_5fold.csv", index=False)
    test.to_csv(output / "final_test.csv", index=False)
    print(f"SSL: {len(ssl)}, supervised: {len(supervised)}, test: {len(test)}")
    print(f"Output: {output}")


if __name__ == "__main__":
    prepare(PRODUCTION_FOLDER, CIRCULATION_FOLDER)
