#!/usr/bin/env python3
"""OPTIONAL (reads legacy data): check whether the legacy datasets_balanced/{bloodmnist,dermamnist}_224.npz
are unmodified copies of the official MedMNIST+ 224 files.

Compares, split by split and array by array, the legacy npz against the official arrays written by
data_pipeline/build_datasets.py (run that first; it verifies the official download's MD5):
  * shape and dtype;
  * values (chunked, never fully in memory) and SHA-256 of the raw bytes;
  * if they differ: per-image hashes, to tell 'same images reordered / subset / balanced resample'
    apart from 'different images', plus class counts on both sides.
Writes results_v2/data/medmnist_copy_check.json and prints a verdict per dataset.

    python tools/verify_medmnist_copies.py [--datasets bloodmnist dermamnist]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared import config  # noqa: E402

CHUNK_ROWS = 512


def member_iter(zf, member):
    """Yield (header, row chunks) of an npz member without loading it fully."""
    f = zf.open(member)
    version = np.lib.format.read_magic(f)
    shape, fortran, dtype = (np.lib.format.read_array_header_1_0(f) if version == (1, 0)
                             else np.lib.format.read_array_header_2_0(f))
    row = int(np.prod(shape[1:])) if len(shape) > 1 else 1

    def chunks():
        left = shape[0]
        while left:
            k = min(CHUNK_ROWS, left)
            yield np.frombuffer(f.read(k * row * dtype.itemsize), dtype=dtype).reshape((k,) + tuple(shape[1:]))
            left -= k
        f.close()
    return tuple(shape), dtype, chunks()


def row_hashes(chunks):
    out = []
    for c in chunks:
        c = np.ascontiguousarray(c)
        out += [hashlib.sha1(r.tobytes()).hexdigest() for r in c]
    return out


def compare(name: str) -> dict:
    legacy = config.LEGACY_DATASET_SOURCES[name][1]
    official_dir = config.DATASET_SOURCES[name][1]
    if not legacy.exists():
        return {"dataset": name, "verdict": "legacy file missing", "legacy": str(legacy)}
    if not official_dir.exists():
        return {"dataset": name, "verdict": "official arrays missing: run data_pipeline/build_datasets.py"}
    res = {"dataset": name, "legacy": str(legacy), "official": str(official_dir), "splits": {}}
    identical = True
    with zipfile.ZipFile(legacy) as zf:
        for split in config.SPLITS:
            for kind in ("images", "labels"):
                key = f"{split}_{kind}"
                off = np.load(official_dir / f"{key}.npy", mmap_mode="r")
                shape, dtype, chunks = member_iter(zf, f"{key}.npy")
                r = {"legacy_shape": list(shape), "official_shape": list(off.shape),
                     "legacy_dtype": str(dtype), "official_dtype": str(off.dtype)}
                same_shape = tuple(shape) == tuple(off.shape) or (
                    kind == "labels" and np.prod(shape) == np.prod(off.shape))
                equal = same_shape
                if same_shape:
                    hl, ho, pos = hashlib.sha256(), hashlib.sha256(), 0
                    offr = off.reshape((off.shape[0],) + tuple(shape[1:])) if kind == "labels" else off
                    for c in chunks:
                        o = np.asarray(offr[pos:pos + len(c)])
                        equal = equal and np.array_equal(c.astype(np.int64) if kind == "labels" else c,
                                                         o.astype(np.int64) if kind == "labels" else o)
                        hl.update(np.ascontiguousarray(c).tobytes()); ho.update(np.ascontiguousarray(o).tobytes())
                        pos += len(c)
                    r.update(values_equal=bool(equal), sha256_legacy=hl.hexdigest(), sha256_official=ho.hexdigest())
                else:
                    r["values_equal"] = False
                if not r["values_equal"]:
                    identical = False
                    if kind == "images":   # characterise the difference
                        _, _, ch = member_iter(zf, f"{key}.npy")
                        lh = row_hashes(ch)
                        oh = row_hashes(np.asarray(off[i:i + CHUNK_ROWS]) for i in range(0, len(off), CHUNK_ROWS))
                        so = set(oh)
                        r.update(legacy_images_in_official=int(sum(h in so for h in lh)), legacy_n=len(lh),
                                 official_n=len(oh), legacy_duplicates=len(lh) - len(set(lh)),
                                 same_multiset=Counter(lh) == Counter(oh))
                    else:
                        _, _, ch = member_iter(zf, f"{key}.npy")
                        lv = np.concatenate([c.reshape(len(c), -1) for c in ch])
                        r.update(legacy_class_counts=np.unique(lv[:, 0], return_counts=True)[1].tolist() if lv.shape[1] == 1 else None,
                                 official_class_counts=np.unique(np.asarray(off).reshape(len(off), -1)[:, 0], return_counts=True)[1].tolist()
                                 if np.asarray(off).reshape(len(off), -1).shape[1] == 1 else None)
                res["splits"][key] = r
    res["verdict"] = ("IDENTICAL to the official MedMNIST+ 224 arrays (values; dtype differences listed per array)"
                      if identical else "DIFFERENT: see per-split details (subset / reordering / resampling counts)")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["bloodmnist", "dermamnist"])
    a = ap.parse_args()
    out = config.RESULTS_ROOT / "data"
    out.mkdir(parents=True, exist_ok=True)
    report = {n: compare(n) for n in a.datasets}
    (out / "medmnist_copy_check.json").write_text(json.dumps(report, indent=2))
    for n, r in report.items():
        print(f"{n}: {r['verdict']}")
    print(f"details: {out / 'medmnist_copy_check.json'}")


if __name__ == "__main__":
    main()
