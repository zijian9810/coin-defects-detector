# Loading and preparing coin images

Use [`coin_data`](../coin_data/) to inspect a photograph or prepare inputs for a new experiment. Install the [Python dependencies](../README.md#setup), then run the examples from the repository root. Keep the same Python session for the examples. No model weights are needed.

## Load the split

Extract both [CoinDefect6k](https://zenodo.org/records/18773634) archives. Set `DATA` to the parent of `dataset_public_manufacturing_defects/` and `dataset_public_circulation_quality/`. Keep the original `.tif` filenames.

```sh
export DATA="/path/to/coin-data"
```

```python
import os
from pathlib import Path

from coin_data import load_dataset

root = Path(os.environ["DATA"])
reference, development = load_dataset(root)
print(len(reference), len(development))  # 4243 880
coin = development[0]
print(coin["image_id"], coin["category"], coin["actual"], coin["fold"])
```

[`__init__.py`](../coin_data/__init__.py) exposes `load_dataset` from [`dataset.py`](../coin_data/dataset.py). It returns two lists without opening the photographs.

- `reference` contains paths to good coins in both `train/good/` folders. Use `root / reference[i]` to locate a photograph.
- `development` contains one dictionary per row of [`supervised_5fold.csv`](../processed_data/supervised_5fold.csv), in file order. Each row gives the relative path, defect category, label (`0` good, `1` defective) and fold (`0` through `4`).

The 880 final test images stay outside both lists. To inspect the development split without downloading photographs, use `development_rows()` from `coin_data.dataset`.

## Choose a preprocessing function

For **one photograph**, use `original_rgb(photo)` to keep its orientation or `prepare_rgb(photo, templates)` to align it. Both functions in [`preprocess.py`](../coin_data/preprocess.py) resize the image and set every pixel outside the rim to pure black. Dark marks inside the rim remain visible. Neither function caches its output.

For **a set of photographs**, the experiments use [`prepare()`](../coin_data/cache.py). It resizes each source photograph directly to the requested size and caches the RGB pixels, masks and alignment details.

| Experiment | Orientation | Image size | Images |
|---|---|---|---|
| ResNet-18 whole-coin kNN | Aligned | 224 × 224 | Reference and development |
| I-JEPA patch kNN | Aligned | 224 × 224 | Reference and development |
| PatchCore | Original or aligned | 128 × 128 | Reference and development |
| I-JEPA linear probe | Original | 224 × 224 | Development only |
| DINO patch kNN | Aligned | 224 × 224 | Reference and development |
| DINO linear probes | Original | 224 × 224 | Development only |

Before encoding, [`encoding.py`](../experiments/utils/encoding.py) scales pixels to the range 0–1. PatchCore uses the ImageNet channel means and standard deviations. The other experiments use 0.5 for both values in each channel. DINO can also use ImageNet statistics in a [separate run](experiments.md#dinov1).

## Prepare one coin

The example below shows both ways to process the same photograph. For alignment, build one template per face from the good reference images and reuse them across photographs.

```python
from PIL import Image
from coin_data.preprocess import build_templates, original_rgb, prepare_rgb

templates = build_templates(root, reference)
with Image.open(root / coin["image_id"]) as photo:
    original = original_rgb(photo)
    pixels, mask, face, angle, alignment_score = prepare_rgb(photo, templates)

print(face, angle, alignment_score)
print(pixels.shape, mask.shape)  # (224, 224, 3) (224, 224)
assert (pixels[~mask] == 0).all()
```

`original_rgb()` calls `prepare_rgb()` with `templates=None` and returns the pixels as a Pillow RGB image. Calling `prepare_rgb()` directly gives you the RGB pixels as a NumPy array, a Boolean mask that is true inside the coin and three alignment details.

`face` identifies the side of the coin (`building` or `number`), and `angle` gives the counterclockwise rotation in degrees. A higher `alignment_score` means the rotated coin matches that face’s template more closely.

Both single-image functions default to 224 × 224 and accept a pair such as `size=(128, 128)`.

## Load and cache images

Choose the call that matches your experiment. `prepare()` takes a single number for the side length of a square image. It defaults to `orientation="aligned"` and `size=224`.

```python
from coin_data.cache import prepare

# Both kNN experiments share these inputs.
knn = prepare(root)

# PatchCore changes only the orientation between runs.
baseline = prepare(root, orientation="original", size=128)
aligned = prepare(root, orientation="aligned", size=128)

# The probe uses only the development rows loaded above.
probe = prepare(root, reference=[], development=development, orientation="original")
```

**The first call builds the cache automatically** under `.coin-cache/inputs/`. Calls with the same photographs, order, orientation and size reuse it. The linear probe also caches its encoder features. When those features are available, it skips image preparation entirely.

- `"aligned"` builds the two templates and rotates each coin to match its face. Both kNN experiments use this default because they compare coins showing the same face.
- `"original"` keeps the photographed orientation and skips template matching. The recorded rotation is zero, and `face` and `alignment_score` are `None`.

By default, `prepare(root)` calls `load_dataset(root)` to get both lists. Pass `reference` and `development` explicitly to reuse a split. Reference images come first, followed by development images in CSV order.

```python
prepared = prepare(root, reference, development)
i = len(reference)  # First development image
assert prepared.index[i]["image_id"] == development[0]["image_id"]
pixels, mask = prepared.images[i], prepared.masks[i]
```

You can also prepare images from the terminal. This optional command builds the cache for PatchCore without rotation.

```sh
python -m coin_data.cache --dataset-root "$DATA" --orientation original --size 128
```

Once you have one defect score per development image, see [Evaluating predictions](evaluation.md).
