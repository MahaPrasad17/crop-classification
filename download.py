"""Download both datasets into data/raw. Re-running skips files already present."""
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).parent / "data" / "raw"
WEIGHTS = Path(__file__).parent / "models" / "resnet18_imagenet.bin"
# torchvision's ImageNet ResNet-18, mirrored by timm.
BACKBONE = "https://huggingface.co/timm/resnet18.tv_in1k/resolve/main/pytorch_model.bin"
EUROSAT = "https://huggingface.co/datasets/blanchon/EuroSAT_RGB/resolve/main/data/{}-00000-of-00001.parquet"
GROUND = "https://www.kaggle.com/api/v1/datasets/download/mdwaquarazam/agricultural-crops-image-classification"


def fetch(url, dest):
    if dest.exists():
        print("have", dest.name)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print("downloading", dest.name)
    req = urllib.request.Request(url, headers={"User-Agent": "dataset-downloader"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)


if __name__ == "__main__":
    for split in ("train", "validation", "test"):
        fetch(EUROSAT.format(split), RAW / "eurosat" / f"{split}.parquet")
    fetch(GROUND, RAW / "ground.zip")
    fetch(BACKBONE, WEIGHTS)
    with zipfile.ZipFile(RAW / "ground.zip") as z:
        z.extractall(RAW / "ground")
