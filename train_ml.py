"""Classical ML baseline: colour, texture and edge features + SVM / forest.

Usage: python train_ml.py satellite|ground
"""
import sys
import time

import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data import LOADERS
from metrics import SEED, occlude, save, score


def features(img):
    """One fixed-length vector per image."""
    rgb = Image.fromarray(np.asarray(img)).resize((64, 64))
    a = np.asarray(rgb, dtype=np.float32) / 255
    hsv = np.asarray(rgb.convert("HSV"), dtype=np.float32) / 255
    parts = [np.histogram(hsv[..., c], bins=24, range=(0, 1))[0] / 4096 for c in range(3)]
    parts += [a.mean((0, 1)), a.std((0, 1))]

    grey = a @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    # Local binary patterns: texture (rows, canopy, bare soil).
    c = grey[1:-1, 1:-1]
    code = np.zeros(c.shape, dtype=np.int32)
    offsets = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]
    for bit, (dy, dx) in enumerate(offsets):
        code |= (grey[dy:dy + 62, dx:dx + 62] >= c) << bit
    parts.append(np.bincount(code.ravel(), minlength=256) / code.size)
    # Gradient orientation histograms on a 4 x 4 grid: furrows, roads, edges.
    gy, gx = np.gradient(grey)
    mag, ang = np.hypot(gx, gy), np.arctan2(gy, gx) % np.pi
    for y in range(0, 64, 16):
        for x in range(0, 64, 16):
            parts.append(np.histogram(ang[y:y + 16, x:x + 16], bins=8, range=(0, np.pi),
                                      weights=mag[y:y + 16, x:x + 16])[0] / 256)
    return np.concatenate(parts).astype(np.float32)


def matrix(images):
    return np.stack([features(i) for i in images])


def main(task):
    start = time.time()
    splits, classes = LOADERS[task]()
    X = {s: matrix(splits[s][0]) for s in splits}
    y = {s: splits[s][1] for s in splits}

    candidates = {
        "svm_c3": make_pipeline(StandardScaler(), SVC(C=3, random_state=SEED)),
        "svm_c10": make_pipeline(StandardScaler(), SVC(C=10, random_state=SEED)),
        "extra_trees": ExtraTreesClassifier(n_estimators=400, n_jobs=-1, random_state=SEED),
    }
    val = {}
    for name, model in candidates.items():
        model.fit(X["train"], y["train"])
        val[name] = score(y["val"], model.predict(X["val"]))["accuracy"]
        print(f"  {name}: val accuracy {val[name]:.3f}", flush=True)
    best = max(val, key=val.get)  # chosen on validation only
    model = candidates[best]

    hidden = score(y["test"], model.predict(matrix(occlude(splits["test"][0]))))
    save(f"{task}_ml", y["test"], model.predict(X["test"]), classes, {
        "model": best, "val_accuracy": val, "occluded_25pct": hidden,
        "seconds": round(time.time() - start)})
    joblib.dump({"model": model, "classes": classes}, f"models/{task}_ml.joblib", compress=3)


if __name__ == "__main__":
    main(sys.argv[1])
