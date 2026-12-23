"""ResNet-18 definition and preprocessing shared by training and inference."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models
from torchvision.transforms import v2

WEIGHTS = Path(__file__).parent / "models" / "resnet18_imagenet.bin"
SIZE = {"satellite": 128, "ground": 224}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build(n_classes, pretrained=False):
    net = models.resnet18()
    if pretrained:  # fetched by download.py
        net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    net.fc = nn.Linear(net.fc.in_features, n_classes)
    return net


def prepare(images, task):
    """List/array of H x W x 3 images -> normalised N x 3 x S x S tensor."""
    size = SIZE[task]
    if task == "satellite":
        x = torch.from_numpy(np.stack([np.asarray(i) for i in images])).permute(0, 3, 1, 2)
        x = F.interpolate(x.float() / 255, size=size, mode="bilinear", align_corners=False)
    else:
        tf = v2.Compose([v2.ToImage(), v2.Resize(size + 32, antialias=True),
                         v2.CenterCrop(size), v2.ToDtype(torch.float32, scale=True)])
        x = torch.stack([tf(np.array(i)) for i in images])
    return (x - MEAN) / STD


@torch.no_grad()
def probabilities(net, images, task, temperature=1.0, batch=128):
    net.eval()
    out = [net(prepare(images[i:i + batch], task)) for i in range(0, len(images), batch)]
    return F.softmax(torch.cat(out) / temperature, dim=1).numpy()
