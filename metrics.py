"""Shared evaluation, so ML and DL numbers are computed the same way."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)

REPORTS = Path(__file__).parent / "reports"
SEED = 42


def occlude(images, fraction=0.25, seed=SEED):
    """Grey square over `fraction` of each H x W x 3 image (simulates hidden fields)."""
    rng = np.random.default_rng(seed)
    out = []
    for img in images:
        a = np.array(img)
        h, w = a.shape[:2]
        bh, bw = int(h * fraction ** 0.5), int(w * fraction ** 0.5)
        y, x = rng.integers(0, h - bh + 1), rng.integers(0, w - bw + 1)
        a[y:y + bh, x:x + bw] = 127
        out.append(a)
    return out


def score(y, pred):
    return {"accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro"))}


def save(name, y, pred, classes, extra):
    REPORTS.mkdir(exist_ok=True)
    result = {**score(y, pred), "n_test": int(len(y)), **extra}
    (REPORTS / f"{name}.json").write_text(json.dumps(result, indent=2))
    (REPORTS / f"{name}_per_class.txt").write_text(classification_report(
        y, pred, labels=range(len(classes)), target_names=classes, zero_division=0, digits=3))
    size = max(7, len(classes) * 0.4)
    fig, ax = plt.subplots(figsize=(size, size))
    ConfusionMatrixDisplay.from_predictions(
        y, pred, labels=range(len(classes)), display_labels=classes, ax=ax,
        xticks_rotation=90, colorbar=False, cmap="Greens")
    ax.set_title(name)
    fig.tight_layout()
    fig.savefig(REPORTS / f"{name}_confusion.png", dpi=110)
    plt.close(fig)
    print(name, json.dumps(result))
    return result
