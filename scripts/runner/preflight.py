#!/usr/bin/env python3
"""Stage 1: can the full run work on this machine? Critical problems exit 1, optional ones only warn.

    python runner/preflight.py [--dry_run]
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runner import gpu, storage  # noqa: E402
from shared import config  # noqa: E402

# installed by setup_aws.sh; the combination the code was written and checked against
PINS = {"torch": "2.8.0", "torchvision": "0.23.0", "torchao": "0.13.0", "tensorrt": "10.13.3.9", "onnx": "1.18.0"}
MIN_FREE_GB, WARN_FREE_GB = 60, 120
MIN_DRIVER = 525          # CUDA 12.x wheels need at least this driver branch


def package_versions() -> dict:
    from importlib import metadata
    out = {}
    for name in ("torch", "torchvision", "timm", "torchao", "tensorrt", "tensorrt-cu12", "onnx", "nvidia-ml-py", "codecarbon", "medmnist", "numpy",
                 "pandas", "scipy", "scikit-learn"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    out["tensorrt"] = out["tensorrt"] or out["tensorrt-cu12"]
    return out


def inside(child: Path, parent: Path) -> bool:
    child, parent = Path(os.path.realpath(child)), Path(os.path.realpath(parent))
    return child == parent or parent in child.parents


def clock_permission() -> tuple:
    """Tries a harmless lock at the maximum clock and undoes it at once."""
    try:
        q = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=clocks.max.sm", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        mhz = q.stdout.strip().splitlines()[0]
        r = subprocess.run(["sudo", "-n", "nvidia-smi", "-i", "0", "-lgc", f"{mhz},{mhz}"], capture_output=True, text=True, timeout=30)
        ok = r.returncode == 0
        undo = gpu.reset_clocks() if ok else ""
        return ok, (f"can lock clocks; reset {'ok' if not undo else 'FAILED: ' + undo}" if ok else (r.stdout + r.stderr).strip()[:200])
    except Exception as e:  # noqa: BLE001
        return False, str(e)[:200]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry_run", action="store_true")
    dry = ap.parse_args().dry_run
    crit, warn = [], []

    def item(name, ok, detail, critical):
        lab = "ok  " if ok else ("STOP" if critical and not dry else "warn")
        print(f"  [{lab}] {name}: {detail}", flush=True)
        if not ok:
            (crit if critical and not dry else warn).append(f"{name}: {detail}")

    g = gpu.query()
    item("GPU", bool(g), f"{g.get('name')}, driver {g.get('driver_version')}, {g.get('memory.total')} MB" if g else "nvidia-smi finds no NVIDIA GPU", True)
    if g:
        item("driver", int(g["driver_version"].split(".")[0]) >= MIN_DRIVER, f"{g['driver_version']} (CUDA 12 packages need >= {MIN_DRIVER})", True)
    import torch
    try:
        ok = torch.cuda.is_available() and float((torch.ones(8, device="cuda") * 2).sum()) == 16.0
        item("PyTorch CUDA", ok, f"torch {torch.__version__}, CUDA {torch.version.cuda}", True)
    except Exception as e:  # noqa: BLE001
        item("PyTorch CUDA", False, repr(e)[:300], True)
    v = package_versions()
    for p, want in PINS.items():
        got = v.get(p)
        item(f"package {p}", got is not None and got.split("+")[0] == want, f"{got or 'not installed'} (expected {want})", got is None)
    for p in ("timm", "nvidia-ml-py", "codecarbon", "medmnist"):
        item(f"package {p}", v.get(p) is not None, v.get(p) or "not installed", p != "codecarbon")

    item("folder outside the code", not inside(config.ROOT, config.REPO_ROOT),
         f"MEDCOMP_ROOT={config.ROOT}" + ("" if not inside(config.ROOT, config.REPO_ROOT) else " is inside the code folder: set MEDCOMP_ROOT to a separate persistent folder"), True)
    kind, why = storage.check(str(config.ROOT))
    item("storage", kind == "persistent", f"{kind}: {why}", False)
    for name, d in (("data", config.DATA_ROOT), ("models", config.MODELS_ROOT), ("results", config.RESULTS_ROOT), ("cache", config.CACHE_ROOT)):
        try:
            d.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=d):
                pass
            free = shutil.disk_usage(d).free / 1e9
            item(f"{name} folder", free >= MIN_FREE_GB, f"{d}: writable, {free:.0f} GB free (need {MIN_FREE_GB}+, {WARN_FREE_GB}+ recommended)", True)
            if MIN_FREE_GB <= free < WARN_FREE_GB:
                warn.append(f"{name}: only {free:.0f} GB free")
        except OSError as e:
            item(f"{name} folder", False, f"{d}: {e}", True)
    missing = [d for d in config.DATASETS if not (config.DATA_ROOT / f"{d}_{config.IMG_SIZE}").exists()]
    print(f"  [info] datasets still to download in stage 3: {missing or 'none'}")

    from shared import energy
    nv = energy._NvmlGpu(0)
    item("NVML energy counter", nv.ok and nv.supports_total_energy, "total-energy counter readable" if nv.ok and nv.supports_total_energy else
         (nv.reason or "no total-energy counter: energy would come from sampled power"), not nv.ok)
    rapl = energy._Rapl()
    item("RAPL (CPU energy)", rapl.ok, "readable" if rapl.ok else f"{rapl.reason}: CPU energy will be missing (normal on virtualized EC2)", False)
    if g:
        ok, why = clock_permission()
        item("clock permissions", ok, why + ("" if ok else ": benchmarks run with unlocked clocks and the clock test is skipped"), False)
        procs = gpu.processes()
        item("GPU is free", not procs, "no other process" if not procs else f"in use by {procs}", True)
    print(f"\npreflight: {len(crit)} critical, {len(warn)} warnings")
    for c in crit:
        print(f"  CRITICAL {c}")
    sys.exit(1 if crit else 0)


if __name__ == "__main__":
    main()
