#!/usr/bin/env python3
"""Build the uint8 val/test caches and the calibration set ahead of time, so that no later energy window or
timing includes building them.

    python build_caches.py [--datasets ...] [--dry_run]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared import config, data  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=config.DATASETS)
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        config.enable_dry_run()
    for ds in a.datasets:
        for split in ("val", "test"):
            x, y = data.cached_split(ds, split)
            print(f"  [{ds}] {split}: {tuple(x.shape)}", flush=True)
        print(f"  [{ds}] calibration: {tuple(data.calibration_tensor(ds).shape)}", flush=True)
