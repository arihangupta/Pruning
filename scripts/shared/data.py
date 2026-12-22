"""Reproducible dataset access.

Three ways to get images, each with one job:

1. `make_loader(...)`  - PIL-based DataLoader (ToPILImage -> Resize -> ToTensor -> Normalize),
   identical to the legacy pipeline. Used ONLY for training and for the labelled
   'naive_pipeline' throughput column.
2. `cached_split(...)` - the split preprocessed once (PIL resize, no augmentation) and stored
   as uint8 NCHW on disk (CACHE_ROOT). `iter_cached(...)` streams it to the GPU and
   normalizes there (`GpuNormalizer`). Used for evaluation and end-to-end efficiency runs.
   Because the cache holds exactly the uint8 pixels the PIL pipeline would feed to ToTensor,
   the normalized tensors match the DataLoader path.
3. `calibration_tensor(...)` - N images (default 512) sampled with a fixed seed from the
   TRAINING split, for PTQ/INT8 calibration. Never test images.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import zlib
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Iterator, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from . import config

SPLITS = ("train", "val", "test")


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seeds python/numpy/torch. `deterministic` applies to training and evaluation only;
    timing code sets cudnn.benchmark=True itself (see efficiency_bench.py)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def _worker_init_fn(worker_id: int) -> None:
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


# ---------------------------------------------------------------------------
# Dataset metadata
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DatasetInfo:
    name: str
    num_classes: int
    multi_label: bool

    @property
    def task(self) -> str:
        return "multilabel" if self.multi_label else "multiclass"


def info(name: str) -> DatasetInfo:
    if name not in config.NUM_CLASSES:
        raise KeyError(f"Unknown dataset {name!r}; expected one of {config.DATASETS}")
    return DatasetInfo(name, config.NUM_CLASSES[name], name in config.MULTI_LABEL_DATASETS)


# ---------------------------------------------------------------------------
# Raw arrays
# ---------------------------------------------------------------------------
def _synthetic_arrays(name: str, split: str):
    di = info(name)
    n = config.SYNTHETIC_SIZES[split]
    rng = np.random.default_rng(zlib.crc32(f"{name}/{split}".encode()))  # stable across processes
    imgs = rng.integers(0, 256, size=(n, config.IMG_SIZE, config.IMG_SIZE, 3), dtype=np.uint8)
    if di.multi_label:
        labels = (rng.random((n, di.num_classes)) < 0.2).astype(np.float32)
        labels[0] = 1.0; labels[1] = 0.0  # make every label have both outcomes
    else:
        labels = (np.arange(n) % di.num_classes).astype(np.int64)
    return imgs, labels


def load_split_arrays(name: str, split: str):
    """Returns (images, labels). images: uint8 memmap (N,H,W) or (N,H,W,C).
    labels: int64 (N,) for multiclass, float32 (N,K) for multi-label."""
    if split not in SPLITS:
        raise ValueError(split)
    kind, path = config.DATASET_SOURCES[name]
    if not Path(path).exists():
        if config.SYNTHETIC_DATA:
            return _synthetic_arrays(name, split)
        raise FileNotFoundError(f"Dataset source not found for {name}: {path} "
                                f"(run build_datasets.py, or set MEDCOMP_SYNTHETIC=1 for smoke tests)")
    if kind == "npz":
        data = np.load(path, mmap_mode="r")
        imgs, labels = data[f"{split}_images"], np.asarray(data[f"{split}_labels"])
    else:
        imgs = np.load(Path(path) / f"{split}_images.npy", mmap_mode="r")
        labels = np.asarray(np.load(Path(path) / f"{split}_labels.npy", mmap_mode="r"))
    if info(name).multi_label:
        labels = labels.astype(np.float32)
    else:
        labels = labels.reshape(-1).astype(np.int64)
    return imgs, labels


def _source_fingerprint(name: str) -> str:
    kind, path = config.DATASET_SOURCES[name]
    if not Path(path).exists():
        return "synthetic"
    files = [Path(path)] if kind == "npz" else sorted(Path(path).glob("*.npy"))
    h = hashlib.sha1()
    for f in files:
        st = f.stat()
        h.update(f"{f.name}:{st.st_size}:{int(st.st_mtime)}".encode())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# PIL pipeline (training + naive_pipeline only)
# ---------------------------------------------------------------------------
def _pil_transforms(augment: str):
    from torchvision import transforms as T
    pre = [T.ToPILImage(), T.Resize((config.IMG_SIZE, config.IMG_SIZE))]
    if augment == "none":
        aug = []
    elif augment == "vit_standard":   # legacy ViT training augmentation
        aug = [T.RandomHorizontalFlip(), T.RandomRotation(15), T.ColorJitter(brightness=0.2, contrast=0.2)]
    else:
        raise ValueError(f"Unknown augment {augment!r}")
    return T.Compose(pre + aug + [T.ToTensor()]), T.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)


class ImageArrayDataset(Dataset):
    def __init__(self, imgs, labels, multi_label: bool, augment: str = "none"):
        self.imgs, self.labels, self.multi_label = imgs, labels, multi_label
        self.tfm, self.normalize = _pil_transforms(augment)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = self.tfm(np.asarray(self.imgs[idx]))
        if x.shape[0] == 1:
            x = x.repeat(3, 1, 1)
        x = self.normalize(x)
        y = torch.from_numpy(np.asarray(self.labels[idx], dtype=np.float32)) if self.multi_label \
            else int(self.labels[idx])
        return x, y


def make_loader(name: str, split: str, batch_size: int, augment: str = "none", shuffle: Optional[bool] = None,
                num_workers: int = 4, seed: int = config.EVAL_SEED, pin_memory: bool = True,
                drop_last: bool = False) -> DataLoader:
    imgs, labels = load_split_arrays(name, split)
    ds = ImageArrayDataset(imgs, labels, info(name).multi_label, augment=augment)
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=(split == "train") if shuffle is None else shuffle,
                      num_workers=num_workers, pin_memory=pin_memory and torch.cuda.is_available(),
                      worker_init_fn=_worker_init_fn, generator=g, drop_last=drop_last,
                      # fresh workers every epoch, seeded from the generator: a resumed run then draws the same
                      # augmentations as an uninterrupted one
                      persistent_workers=False)


def make_loaders(name: str, batch_size: int, eval_batch_size: Optional[int] = None, augment_train: str = "none",
                 num_workers: int = 4, seed: int = config.EVAL_SEED):
    """(train, val, test) PIL loaders. Prefer iter_cached() for val/test evaluation."""
    eb = eval_batch_size or batch_size
    return (make_loader(name, "train", batch_size, augment_train, True, num_workers, seed),
            make_loader(name, "val", eb, "none", False, num_workers, seed),
            make_loader(name, "test", eb, "none", False, num_workers, seed))


def limit_batches(iterable, n: Optional[int]):
    """islice wrapper used for --dry_run (n=None means no limit)."""
    return iterable if n is None else islice(iterable, n)


# ---------------------------------------------------------------------------
# Cached uint8 tensors (evaluation + end-to-end efficiency)
# ---------------------------------------------------------------------------
def _to_uint8_chw(img: np.ndarray) -> np.ndarray:
    """Exactly the pixels the PIL pipeline hands to ToTensor, as uint8 CHW with 3 channels."""
    from PIL import Image
    pil = Image.fromarray(np.asarray(img))
    pil = pil.resize((config.IMG_SIZE, config.IMG_SIZE), Image.BILINEAR) \
        if pil.size != (config.IMG_SIZE, config.IMG_SIZE) else pil
    a = np.asarray(pil, dtype=np.uint8)
    if a.ndim == 2:
        a = np.repeat(a[:, :, None], 3, axis=2)
    elif a.shape[2] == 1:
        a = np.repeat(a, 3, axis=2)
    return np.ascontiguousarray(a.transpose(2, 0, 1))


def _build_u8(imgs, idx: np.ndarray, out_path: Optional[Path]) -> np.ndarray:
    shape = (len(idx), 3, config.IMG_SIZE, config.IMG_SIZE)
    if out_path is None:
        out = np.empty(shape, dtype=np.uint8)
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".tmp.npy")
        out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=shape)
    for j, i in enumerate(idx):
        out[j] = _to_uint8_chw(imgs[int(i)])
    if out_path is not None:
        out.flush()
        del out
        os.replace(tmp, out_path)
        return np.load(out_path, mmap_mode="r")
    return out


def cached_split(name: str, split: str = "test") -> Tuple[torch.Tensor, np.ndarray]:
    """uint8 tensor (N,3,224,224) backed by an on-disk memmap, and the labels array.
    Built on first use; rebuilt if the source dataset file changed."""
    imgs, labels = load_split_arrays(name, split)
    fp = _source_fingerprint(name)
    d = config.CACHE_ROOT / "tensors"
    x_path, y_path, m_path = d / f"{name}_{split}_u8.npy", d / f"{name}_{split}_labels.npy", d / f"{name}_{split}.json"
    manifest = json.loads(m_path.read_text()) if m_path.exists() else {}
    if not (x_path.exists() and y_path.exists() and manifest.get("fingerprint") == fp
            and manifest.get("n") == len(labels)):
        if fp == "synthetic":
            return CachedU8(_build_u8(imgs, np.arange(len(labels)), None)), labels
        config.assert_new_output_path(d)
        print(f"[data] building cached uint8 tensor for {name}/{split} ({len(labels)} images) -> {x_path}")
        _build_u8(imgs, np.arange(len(labels)), x_path)
        np.save(y_path, labels)
        m_path.write_text(json.dumps({"fingerprint": fp, "n": int(len(labels)), "dataset": name,
                                      "split": split, "shape": [int(len(labels)), 3, config.IMG_SIZE, config.IMG_SIZE],
                                      "dtype": "uint8", "resize": "PIL bilinear (identity at 224)"}, indent=2))
    return CachedU8(np.load(x_path, mmap_mode="r")), np.load(y_path)


class CachedU8:
    """Lazy view over the on-disk uint8 cache (ChestMNIST test is ~3.4 GB, so it is never
    materialized). Supports len(), .shape and slicing; slices come back as torch tensors."""

    def __init__(self, arr):
        self.arr = arr
        self.shape = arr.shape
        self.dtype = torch.uint8

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, sl):
        return torch.from_numpy(np.ascontiguousarray(self.arr[sl]))


class GpuNormalizer:
    """uint8 NCHW (on device) -> normalized float in the requested dtype (math in fp32)."""

    def __init__(self, device, dtype=torch.float32):
        self.device, self.dtype = torch.device(device), dtype
        self.mean = torch.tensor(config.IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1) * 255.0
        self.std = torch.tensor(config.IMAGENET_STD, device=self.device).view(1, 3, 1, 1) * 255.0

    def __call__(self, x_u8: torch.Tensor) -> torch.Tensor:
        return ((x_u8.to(self.device, non_blocking=True).float() - self.mean) / self.std).to(self.dtype)


def iter_cached(name: str, split: str, batch_size: int, device, dtype=torch.float32,
                max_batches: Optional[int] = None, x_u8=None, labels=None) -> Iterator[Tuple[torch.Tensor, np.ndarray]]:
    """Yields (normalized input on device, labels numpy) from the uint8 cache, in order."""
    if x_u8 is None:
        x_u8, labels = cached_split(name, split)
    norm = GpuNormalizer(device, dtype)
    use_pin = torch.device(device).type == "cuda"
    n = len(labels)
    for b, start in enumerate(range(0, n, batch_size)):
        if max_batches is not None and b >= max_batches:
            break
        xb = x_u8[start:start + batch_size]
        if use_pin:
            xb = xb.pin_memory()
        yield norm(xb), labels[start:start + batch_size]


# ---------------------------------------------------------------------------
# Calibration set (TRAINING split only)
# ---------------------------------------------------------------------------
def calibration_tensor(name: str, n: int = config.CALIB["n_images"], seed: int = config.EVAL_SEED) -> torch.Tensor:
    """uint8 (n,3,224,224) sampled without replacement from the TRAIN split with a fixed seed."""
    imgs, labels = load_split_arrays(name, "train")
    n = min(n, len(labels))
    idx = np.sort(np.random.default_rng(seed).choice(len(labels), size=n, replace=False))
    fp = _source_fingerprint(name)
    if fp == "synthetic":
        return torch.from_numpy(_build_u8(imgs, idx, None))
    d = config.CACHE_ROOT / "calib"
    path = d / f"{name}_train_calib{n}_seed{seed}_{fp}_u8.npy"
    if not path.exists():
        config.assert_new_output_path(d)
        _build_u8(imgs, idx, path)
        np.save(d / f"{name}_train_calib{n}_seed{seed}_{fp}_indices.npy", idx)
    return torch.from_numpy(np.asarray(np.load(path)))


def calibration_batches(name: str, device, batch_size: int = config.CALIB["batch_size"],
                        dtype=torch.float32, n: int = config.CALIB["n_images"], seed: int = config.EVAL_SEED):
    """List of normalized calibration batches on `device`."""
    x = calibration_tensor(name, n, seed)
    norm = GpuNormalizer(device, dtype)
    return [norm(x[i:i + batch_size]) for i in range(0, len(x), batch_size)]
