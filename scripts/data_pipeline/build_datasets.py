#!/usr/bin/env python3
"""Build all four datasets reproducibly from the official MedMNIST+ 224x224 releases (review 8.1).

For each of bloodmnist, dermamnist, pathmnist, chestmnist:
  1. download <name>_224.npz from the URL in medmnist.INFO and verify its MD5 (MD5_224);
  2. stream each split's images/labels out of the npz, one split at a time and in row chunks, into
     UNCOMPRESSED DATA_ROOT/<name>_224/{split}_images.npy / {split}_labels.npy (compressed .npz members
     cannot be memory-mapped; streaming means even PathMNIST train, ~13.5 GB, never sits in RAM);
  3. record a manifest (URL, MD5, per-split shapes, dtypes, SHA-256 of every array) in
     DATA_ROOT/manifest.json.

The full official splits are used for every dataset: no trimming, subsampling or class balancing
(the legacy datasets_balanced/pathmnist was trimmed and balanced; OCTMNIST/TissueMNIST are not used).
The pipeline loads these files with mmap_mode="r" (shared/data.py).

    python build_datasets.py [--datasets ...] [--keep_npz]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared import config  # noqa: E402

CHUNK_BYTES = 256 * 2 ** 20


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(2 ** 24), b""):
            h.update(b)
    return h.hexdigest()


def sha256_array(path: Path) -> str:
    a = np.load(path, mmap_mode="r")
    h = hashlib.sha256()
    flat = a.reshape(len(a), -1) if a.ndim > 1 else a.reshape(-1, 1)
    step = max(1, CHUNK_BYTES // max(1, flat[0].nbytes))
    for i in range(0, len(flat), step):
        h.update(np.ascontiguousarray(flat[i:i + step]).tobytes())
    return h.hexdigest()


def download(name: str, raw_dir: Path) -> tuple:
    from medmnist import INFO
    url, md5 = INFO[name][f"url_{config.IMG_SIZE}"], INFO[name][f"MD5_{config.IMG_SIZE}"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    dst = raw_dir / f"{name}_{config.IMG_SIZE}.npz"
    if dst.exists() and md5sum(dst) == md5:
        print(f"  [{name}] cached {dst}")
        return dst, url, md5
    print(f"  [{name}] downloading {url}")
    tmp = dst.with_suffix(".part")
    last = [0.0]

    def hook(blocks, size, total):
        if time.time() - last[0] > 30:
            last[0] = time.time()
            print(f"  [progress] {name}: downloaded {blocks * size / 1e9:.1f} of {total / 1e9:.1f} GB", flush=True)
    urllib.request.urlretrieve(url, tmp, hook)
    got = md5sum(tmp)
    if got != md5:
        tmp.unlink()
        raise RuntimeError(f"{name}: MD5 mismatch ({got} != {md5})")
    tmp.rename(dst)
    return dst, url, md5


def stream_member(zf: zipfile.ZipFile, member: str, out: Path) -> tuple:
    """Copy one .npy member of an npz to an uncompressed .npy without loading it into memory."""
    with zf.open(member) as f:
        version = np.lib.format.read_magic(f)
        shape, fortran, dtype = (np.lib.format.read_array_header_1_0(f) if version == (1, 0)
                                 else np.lib.format.read_array_header_2_0(f))
        if fortran:
            raise ValueError(f"{member}: fortran-ordered arrays are not supported")
        tmp = out.with_suffix(".part.npy")
        mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=dtype, shape=shape)
        flat = mm.reshape(-1)
        n_items = flat.size
        step = max(1, CHUNK_BYTES // dtype.itemsize)
        pos = 0
        while pos < n_items:
            k = min(step, n_items - pos)
            buf = f.read(k * dtype.itemsize)
            if len(buf) != k * dtype.itemsize:
                raise IOError(f"{member}: truncated")
            flat[pos:pos + k] = np.frombuffer(buf, dtype=dtype)
            pos += k
        mm.flush()
        del mm, flat
    tmp.rename(out)
    return tuple(int(x) for x in shape), str(dtype)


# What the legacy runs used instead (review 8.1), recorded so the provenance change is visible in the data itself.
LEGACY_NOTES = {
    "pathmnist": "legacy datasets_balanced/pathmnist_224.npz: trimmed, class-balanced subsample of train/val/test "
                 "(made with legacy LargeMnist.py + class_balance.py); its test split was class-balanced and "
                 "subsampled, so legacy PathMNIST test metrics are not comparable",
    "bloodmnist": "legacy datasets_balanced/bloodmnist_224.npz: origin not recorded; "
                  "tools/verify_medmnist_copies.py tests whether it equals this official file",
    "dermamnist": "legacy datasets_balanced/dermamnist_224.npz: origin not recorded; "
                  "tools/verify_medmnist_copies.py tests whether it equals this official file",
    "chestmnist": "legacy datasets_npy/chestmnist_224 (official splits, same layout)",
}


def build(name: str, keep_npz: bool) -> dict:
    out_dir = config.DATASET_SOURCES[name][1]
    out_dir.mkdir(parents=True, exist_ok=True)
    npz, url, md5 = download(name, config.DATA_ROOT / "_raw")
    entry = {"dataset": name, "url": url, "md5_224": md5, "source_npz": str(npz), "built": time.strftime("%Y-%m-%d %H:%M:%S"),
             "trimmed": False, "class_balanced": False, "replaces_legacy": LEGACY_NOTES.get(name, ""), "splits": {}}
    with zipfile.ZipFile(npz) as zf:
        for split in config.SPLITS:
            sp = {}
            for kind in ("images", "labels"):
                out = out_dir / f"{split}_{kind}.npy"
                if out.exists():
                    a = np.load(out, mmap_mode="r")
                    shape, dtype = tuple(a.shape), str(a.dtype)
                else:
                    print(f"  [{name}] {split}_{kind} -> {out}")
                    shape, dtype = stream_member(zf, f"{split}_{kind}.npy", out)
                sp[kind] = {"shape": list(shape), "dtype": dtype, "sha256": sha256_array(out)}
            entry["splits"][split] = sp
    if not keep_npz:
        npz.unlink()
    return entry


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=config.DATASETS)
    ap.add_argument("--keep_npz", action="store_true", help="keep the downloaded npz (needed by verify_medmnist_copies.py)")
    ap.add_argument("--dry_run", action="store_true", help="download nothing; only check that the arrays can be read")
    args = ap.parse_args()
    if args.dry_run:
        from shared import data
        for name in args.datasets:
            print(f"  [{name}] " + ", ".join(f"{s}={len(data.load_split_arrays(name, s)[1])}" for s in config.SPLITS)
                  + (" (synthetic)" if data._source_fingerprint(name) == "synthetic" else ""))
        return
    config.assert_new_output_path(config.DATA_ROOT)
    man_path = config.DATA_ROOT / "manifest.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {}
    for name in args.datasets:
        manifest[name] = build(name, args.keep_npz)
        tmp = man_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, indent=2))
        tmp.replace(man_path)
        print(f"  [{name}] " + ", ".join(f"{s}={manifest[name]['splits'][s]['images']['shape'][0]}" for s in config.SPLITS))
    print(f"manifest: {man_path}")


if __name__ == "__main__":
    main()
