"""Label images with a trained model and flag the ones a person should check.

Usage: python predict.py satellite|ground IMAGE_OR_FOLDER [--csv out.csv]
"""
import argparse
import csv
from pathlib import Path

import torch
from PIL import Image

from data import CULTIVATED
from model import build, probabilities

MODELS = Path(__file__).parent / "models"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}


def load(task):
    # weights_only: the checkpoint is read as data, never executed.
    ckpt = torch.load(MODELS / f"{task}_dl.pt", map_location="cpu", weights_only=True)
    net = build(len(ckpt["classes"]))
    net.load_state_dict(ckpt["state"])
    return net.eval(), ckpt


def predict(task, images, loaded=None):
    """One dict per PIL image: top-3 labels and whether it needs human review."""
    net, ckpt = loaded or load(task)
    images = [i.convert("RGB") for i in images]
    if task == "satellite":
        images = [i.resize((64, 64)) for i in images]  # the training tile size
    results = []
    for p in probabilities(net, images, task, ckpt["temperature"]):
        top = [(ckpt["classes"][i], float(p[i])) for i in p.argsort()[::-1][:3]]
        row = {"label": top[0][0], "confidence": top[0][1], "top3": top,
               "needs_review": bool(top[0][1] < ckpt["threshold"])}
        if task == "satellite":
            row["cultivated"] = top[0][0] in CULTIVATED
        results.append(row)
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=["satellite", "ground"])
    ap.add_argument("path", type=Path)
    ap.add_argument("--csv", type=Path)
    args = ap.parse_args()

    if args.path.is_dir():
        paths = sorted(p for p in args.path.rglob("*") if p.suffix.lower() in EXTENSIONS)
    else:
        paths = [args.path]
    if not paths:
        ap.error(f"no images in {args.path}")
    results = predict(args.task, [Image.open(p) for p in paths])

    for path, r in zip(paths, results):
        flag = "  REVIEW" if r["needs_review"] else ""
        print(f"{path.name}: {r['label']} ({r['confidence']:.0%}){flag}")
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["file", "label", "confidence", "needs_review"])
            w.writerows([str(p), r["label"], f"{r['confidence']:.4f}", r["needs_review"]]
                        for p, r in zip(paths, results))


if __name__ == "__main__":
    main()
