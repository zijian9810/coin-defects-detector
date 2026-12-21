"""Load only good training coins and the published five-fold development split."""
import csv
from pathlib import Path, PurePosixPath

MANUFACTURING = "dataset_public_manufacturing_defects"
FAMILIES = (MANUFACTURING, "dataset_public_circulation_quality")
MANIFEST = Path(__file__).resolve().parents[1] / "processed_data/supervised_5fold.csv"


def coin_files(folder: Path):
    return sorted(path for path in folder.rglob("*.tif") if path.is_file())


def image_id(path):
    """Keep the part of a file path starting at the dataset folder."""
    parts = PurePosixPath(str(path).replace("\\", "/")).parts
    roots = [part for part in parts if part in FAMILIES]
    if len(roots) != 1:
        raise ValueError(f"Expected one dataset folder in {path}")
    relative = parts[parts.index(roots[0]):]
    if ".." in relative:
        raise ValueError(f"Invalid dataset path: {path}")
    return "/".join(relative)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, *, lineterminator="\r\n"):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator=lineterminator)
        writer.writeheader()
        writer.writerows(rows)


def development_rows(manifest=MANIFEST):
    development = []
    for row in read_csv(manifest):
        development.append({
            "image_id": image_id(row["path"]),
            "actual": int(row["label"]),
            "category": row["category"],
            "fold": int(row["fold"])
        })
    return development


def match_manifest(rows):
    """Use the published labels and folds, keeping the detector's image order."""
    remaining = {row["image_id"]: row for row in development_rows()}
    matched = []
    for row in rows:
        name = image_id(row["image_id"])
        coin = remaining.pop(name, None)
        if coin is None:
            raise ValueError(f"Duplicate or unknown image: {name}")
        for field in ("actual", "fold", "category"):
            if str(row[field]) != str(coin[field]):
                raise ValueError(f"Incorrect {field} for {name}")
        record = row.copy()
        record.update(coin)
        matched.append(record)
    if remaining:
        raise ValueError(f"Missing {len(remaining)} development scores")
    return matched


def ordered_ids(reference: list[str], development: list[dict]) -> list[str]:
    """Keep the reference bank first, then the development images in CSV order."""
    return reference + [row["image_id"] for row in development]


def load_dataset(root: Path, manifest=MANIFEST) -> tuple[list[str], list[dict]]:
    """Return good training image IDs and labeled development rows in manifest order."""
    reference = []
    for family in FAMILIES:
        folder = root / family / "train/good"
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing good training folder: {folder}")
        reference.extend(p.relative_to(root).as_posix() for p in coin_files(folder))
    development = development_rows(manifest)
    ids = ordered_ids(reference, development)
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate image ID in training or development data")
    return reference, development
