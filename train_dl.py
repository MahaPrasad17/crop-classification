"""Deep learning: fine-tune an ImageNet ResNet-18 on CPU.

Usage: python train_dl.py satellite|ground
"""
import copy
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.transforms import v2

from data import CULTIVATED, LOADERS
from metrics import SEED, occlude, save, score
from model import MEAN, SIZE, STD, build, prepare, probabilities

CONFIG = {
    "satellite": {"epochs": 4, "batch": 64, "lr": 1e-3, "target": 0.99},
    "ground": {"epochs": 15, "batch": 32, "lr": 1e-3, "target": 0.90},
}


def train_batch(images, idx, task, augment):
    if task == "satellite":
        x = prepare(images[idx], task)
        # Aerial views have no "up", so flips and quarter turns are all valid.
        if torch.rand(1) < 0.5:
            x = x.flip(3)
        x = torch.rot90(x, int(torch.randint(4, (1,))), (2, 3))
        # Hide random patches so the model cannot depend on seeing the whole tile.
        erase = v2.RandomErasing(p=0.5, scale=(0.05, 0.35))
        return torch.stack([erase(i) for i in x])
    x = torch.stack([augment(images[i]) for i in idx])
    return (x - MEAN) / STD


def fit_temperature(logits_probs, y):
    """Pick the softmax temperature with the lowest validation loss."""
    logp = np.log(np.clip(logits_probs, 1e-12, 1))
    best, best_loss = 1.0, np.inf
    for t in np.linspace(0.5, 3, 51):
        p = torch.log_softmax(torch.from_numpy(logp / t), 1)
        loss = F.nll_loss(p, torch.from_numpy(y)).item()
        if loss < best_loss:
            best, best_loss = float(t), loss
    return best


def pick_threshold(probs, y, target):
    """Lowest confidence at which auto-accepted validation labels reach `target`."""
    conf, correct = probs.max(1), probs.argmax(1) == y
    for t in np.unique(conf):
        if correct[conf >= t].mean() >= target:
            return float(t)
    return 1.0


def main(task):
    torch.manual_seed(SEED)
    start = time.time()
    cfg = CONFIG[task]
    splits, classes = LOADERS[task]()
    (xtr, ytr), (xva, yva), (xte, yte) = splits["train"], splits["val"], splits["test"]

    net = build(len(classes), pretrained=True)
    frozen = []
    if task == "ground":  # ~600 images: train only the last block and the head
        frozen = [net.conv1, net.bn1, net.layer1, net.layer2, net.layer3]
        for m in frozen:
            m.requires_grad_(False)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.01)
    steps = int(np.ceil(len(ytr) / cfg["batch"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg["lr"], total_steps=steps * cfg["epochs"])
    augment = v2.Compose([
        v2.ToImage(), v2.RandomResizedCrop(SIZE[task], scale=(0.6, 1.0), antialias=True),
        v2.RandomHorizontalFlip(), v2.ColorJitter(0.2, 0.2, 0.2),
        v2.ToDtype(torch.float32, scale=True), v2.RandomErasing(p=0.3)])

    best_acc, best_state, history = -1.0, None, []
    for epoch in range(cfg["epochs"]):
        net.train()
        for m in frozen:
            m.eval()
        losses = []
        for step, idx in enumerate(torch.randperm(len(ytr)).split(cfg["batch"])):
            idx = idx.numpy()
            loss = F.cross_entropy(net(train_batch(xtr, idx, task, augment)),
                                   torch.from_numpy(ytr[idx]), label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
            if step % 50 == 0:
                print(f"  epoch {epoch + 1} step {step}/{steps} loss {loss.item():.3f} "
                      f"({time.time() - start:.0f}s)", flush=True)
        acc = score(yva, probabilities(net, xva, task).argmax(1))["accuracy"]
        history.append({"loss": float(np.mean(losses)), "val_accuracy": acc})
        print(f"epoch {epoch + 1}/{cfg['epochs']} val accuracy {acc:.3f}", flush=True)
        if acc > best_acc:
            best_acc, best_state = acc, copy.deepcopy(net.state_dict())
    net.load_state_dict(best_state)

    # Temperature and review threshold come from validation; test is scored once.
    val_probs = probabilities(net, xva, task)
    temperature = fit_temperature(val_probs, yva)
    threshold = pick_threshold(probabilities(net, xva, task, temperature), yva, cfg["target"])
    probs = probabilities(net, xte, task, temperature)
    pred, accepted = probs.argmax(1), probs.max(1) >= threshold

    extra = {
        "model": "resnet18", "history": history,
        "occluded_25pct": score(yte, probabilities(net, occlude(xte), task).argmax(1)),
        "review": {"threshold": threshold, "temperature": temperature,
                   "auto_accepted_share": float(accepted.mean()),
                   "auto_accepted_accuracy":
                       float((pred[accepted] == yte[accepted]).mean()) if accepted.any() else None},
        "seconds": round(time.time() - start),
    }
    if task == "satellite":
        crop = np.array([c in CULTIVATED for c in classes])
        extra["cultivated_vs_not"] = score(crop[yte], crop[pred])
    save(f"{task}_dl", yte, pred, classes, extra)
    torch.save({"state": best_state, "classes": classes, "temperature": temperature,
                "threshold": threshold}, f"models/{task}_dl.pt")


if __name__ == "__main__":
    main(sys.argv[1])
