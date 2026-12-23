"""Load both datasets with fixed, leak-free train/val/test splits."""
import io
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

RAW = Path(__file__).parent / "data" / "raw"
SEED = 42
SPLITS = ("train", "val", "test")

SATELLITE_CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
]
# Pasture is grazing land, not a sown crop, so it counts as uncultivated here.
CULTIVATED = {"AnnualCrop", "PermanentCrop"}


def load_satellite():
    """{split: (uint8 images N x 64 x 64 x 3, labels)} using the published splits."""
    out = {}
    for split, name in zip(SPLITS, ("train", "validation", "test")):
        df = pd.read_parquet(RAW / "eurosat" / f"{name}.parquet")
        images = np.stack([
            np.asarray(Image.open(io.BytesIO(cell["bytes"])).convert("RGB"))
            for cell in df["image"]
        ])
        out[split] = (images, df["label"].to_numpy(dtype=np.int64))
    return out, SATELLITE_CLASSES


def _dhash(img):
    g = np.asarray(img.convert("L").resize((9, 8)), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).ravel()


def _near_duplicate_groups(hashes, max_bits=6):
    """Union-find over perceptual hashes, so look-alike photos share a split."""
    parent = list(range(len(hashes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    h = np.array(hashes)
    for i in range(len(h)):
        close = np.flatnonzero((h[i + 1:] != h[i]).sum(axis=1) <= max_bits) + i + 1
        for j in close:
            parent[find(int(j))] = find(i)
    return np.array([find(i) for i in range(len(h))])


def load_ground():
    """{split: (list of PIL images, labels)}; about 70/15/15, stratified by class."""
    root = RAW / "ground" / "Agricultural-crops"
    classes = sorted(p.name for p in root.iterdir() if p.is_dir())
    images, labels = [], []
    for label, name in enumerate(classes):
        for path in sorted((root / name).iterdir()):
            img = Image.open(path).convert("RGB")
            img.thumbnail((512, 512))
            images.append(img)
            labels.append(label)
    labels = np.array(labels, dtype=np.int64)
    groups = _near_duplicate_groups([_dhash(i) for i in images])

    folds = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    fold = np.empty(len(labels), dtype=int)
    for k, (_, idx) in enumerate(folds.split(labels, labels, groups)):
        fold[idx] = k
    index = {"test": fold == 0, "val": fold == 1, "train": fold > 1}
    out = {
        s: ([images[i] for i in np.flatnonzero(index[s])], labels[index[s]])
        for s in SPLITS
    }
    return out, classes


LOADERS = {"satellite": load_satellite, "ground": load_ground}
