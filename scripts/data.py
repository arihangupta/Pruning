"""MedMNIST 224x224 (official splits): download once, then read batches straight from disk to the GPU."""
import hashlib
import math
import urllib.request
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

from config import DATASETS, MULTILABEL, ROOT, SEED, TEST

DEV = "cuda" if torch.cuda.is_available() else "cpu"
MD5 = {"bloodmnist": "b718ff6835fcbdb22ba9eacccd7b2601", "dermamnist": "8974907d8e169bef5f5b96bc506ae45d",
       "pathmnist": "2c51a510bcdc9cf8ddb2af93af1eadec", "chestmnist": "45bd33e6f06c3e8cdb481c74a89152aa"}


def download(ds):
    d = ROOT / "data" / ds
    if TEST or (d / "done").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(f"https://zenodo.org/records/10519652/files/{ds}_224.npz?download=1", d / "raw.npz")
    with open(d / "raw.npz", "rb") as f:
        md5 = hashlib.md5()
        while chunk := f.read(1 << 24):
            md5.update(chunk)
    assert md5.hexdigest() == MD5[ds], f"{ds}: damaged download"
    zipfile.ZipFile(d / "raw.npz").extractall(d)
    (d / "raw.npz").unlink()
    (d / "done").touch()


def arrays(ds, split):
    if TEST:
        n, c, g = 128, DATASETS[ds], np.random.default_rng(0)
        y = g.integers(0, 2, (n, c)) if ds == MULTILABEL else np.arange(n)[:, None] % c
        return g.integers(0, 256, (n, 224, 224, 3), dtype=np.uint8), y
    d = ROOT / "data" / ds
    return np.load(d / f"{split}_images.npy", mmap_mode="r"), np.load(d / f"{split}_labels.npy")


def flip_rotate_jitter(x, g):
    """Random left-right flip, rotation up to 15 degrees, brightness and contrast +-20%, drawn for each image."""
    r = torch.rand(4, len(x), generator=g, device=DEV)
    angle, flip, zero = (r[0] * 30 - 15) * math.pi / 180, (r[1] < 0.5) * 2 - 1, torch.zeros(len(x), device=DEV)
    turn = torch.stack([angle.cos() * flip, -angle.sin(), zero, angle.sin() * flip, angle.cos(), zero], 1).view(-1, 2, 3)
    x = F.grid_sample(x, F.affine_grid(turn, x.shape, align_corners=False), mode="nearest", align_corners=False)
    bright, contrast = (0.8 + 0.4 * r[2:]).view(2, -1, 1, 1, 1)
    x = (x * bright).clamp(0, 1)
    gray = (x * torch.tensor([.299, .587, .114], device=DEV).view(3, 1, 1)).sum(1).mean((1, 2)).view(-1, 1, 1, 1)
    return (contrast * x + (1 - contrast) * gray).clamp(0, 1)


def batches(ds, split, size, epoch=None, augment=False):
    """Normalized images and labels on the GPU; shuffled if `epoch` is given (the same way every time for one epoch)."""
    x, y = arrays(ds, split)
    order = np.arange(len(x)) if epoch is None else np.random.default_rng([SEED, epoch]).permutation(len(x))
    mean, std = (torch.tensor(v, device=DEV).view(1, 3, 1, 1) for v in ([.485, .456, .406], [.229, .224, .225]))
    g = torch.Generator(DEV).manual_seed(SEED + (epoch or 0))
    for i in range(0, len(x), size):
        idx = np.sort(order[i:i + size])
        img = torch.from_numpy(x[idx]).to(DEV).float() / 255
        img = img.permute(0, 3, 1, 2) if img.ndim == 4 else img[:, None].expand(-1, 3, -1, -1)
        img = flip_rotate_jitter(img, g) if augment else img
        lab = torch.from_numpy(y[idx]).to(DEV)
        yield (img - mean) / std, lab.float() if ds == MULTILABEL else lab[:, 0].long()
