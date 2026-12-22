#!/usr/bin/env python3
"""Efficiency measurement (review Section 5), deduplicated, uniform and adaptive.

ONE protocol for all four datasets; accuracy is NOT measured here (bootstrap_eval.py always uses the full
test sets). Run order on the benchmarking machine:

  1. python efficiency_bench.py --prepare        build every TensorRT engine / INT8 calibration / torchao
                                                  variant (quantize.make_variants, reused if present) and
                                                  write signatures.csv. Nothing is timed.
  2. python validate_protocol.py                 head-size check + adaptive vs full protocol (~10 variants)
  3. python efficiency_bench.py                  main benchmark (uses validate_protocol's energy window)

Deduplication: each variant's shape signature = hash of all layer shapes excluding the classification head
+ precision + backend (shared/signature.py). Each unique signature is measured ONCE (on its representative
variant: first dataset in config order) and the rows are mapped to every (dataset, variant) sharing it;
every mapped row carries `signature`, `measured_on_dataset` and `measured_model_id`.

Per unique signature (GPU backends: torch_eager fp32/fp16/amp_fp16/bf16, tensorrt fp32/fp16/int8,
torchao int8/int4 when built):
  static    once: peak allocated/activation memory at bs 1 and 32 (+ TensorRT device memory); params,
            weight bytes and FLOPs come from each variant's own meta.
  timing    model-only (pre-allocated device input, no dataloader): warmup until 3 consecutive 1 s windows
            differ < 2% (cap 10 s); torch.utils.benchmark blocked_autorange(min_run_time=2 s) at bs
            1/8/32/128 (OOM -> larger sizes skipped); bs=1 latency p50/p95 over >= 300 iterations.
  energy    NVML energy per image at bs 1 and 32 in 1 s slices: >= 10 s, extended in 5 s steps until the
            95% CI half-width of J/image is <= 2% of the mean, cap 30 s (window length + achieved precision
            recorded). Idle power: 30 s at process start, re-measured every 60 min; the analysis subtracts
            the NEAREST idle measurement.
  profile   once (repeat 0): one profiler trace, 50 batches at bs=32 -> GPU busy/idle fraction.
torch_cpu fp32/int8: timing + latency + RAPL energy at bs 1 and 8 on all physical cores.
Per dataset, fp32 baselines only: end-to-end throughput from the cached uint8 tensor and H2D copy time on a
fixed 2,048-image test subset (the first 2,048 images).

Repeats: 3 fresh processes, each benchmarking all signatures in a randomized order (seeded per repeat); then
up to 2 more fresh-process repeats for signatures whose CV across repeats exceeds 3% (throughput or energy).
Before each variant: wait until GPU temperature <= session idle temperature + 5 C (cap 60 s); no fixed
sleeps. Every measurement row is written immediately; a restart skips completed
(signature, kind, batch size, repeat) units.

Run hygiene: aborts if other processes use the GPU (unless --allow_shared); --lock_clocks sets persistence
mode + nvidia-smi -lgc (needs passwordless sudo). cudnn.benchmark=True for timing.

Outputs (results_v2/efficiency/):
  signatures.csv                     (dataset, model_id, run precision) -> signature, representative
  measurements/{static,timing,energy,profile,overhead,idle}.jsonl raw rows, keyed by signature
  static_metrics.csv timing.csv energy.csv profile.csv overhead.csv   mapped to every (dataset, variant)
  timing_summary.csv energy_summary.csv saturation.csv profile_summary.csv overhead_summary.csv
  comparisons.csv measurement_summary.csv env.json

    python efficiency_bench.py --prepare
    python efficiency_bench.py [--repeats 3] [--allow_shared] [--lock_clocks] [--dry_run]
    python efficiency_bench.py --analyze_only
    python efficiency_bench.py --plan              counts + GPU-hour estimate from signatures.csv
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import artifacts, backends, config, data, energy, signature, stats  # noqa: E402

CFG = dict(config.EFFICIENCY)
STATE = {"protocol": "adaptive", "subdir": "", "validation_file": None, "dry_run": False}
KINDS = ("static", "timing", "energy", "profile", "overhead", "idle")


def eff_root() -> Path:
    return config.RESULTS_ROOT / "efficiency"


def out_dir() -> Path:
    d = eff_root() / STATE["subdir"] if STATE["subdir"] else eff_root()
    (d / "measurements").mkdir(parents=True, exist_ok=True)
    return d


def mpath(kind: str) -> Path:
    return out_dir() / "measurements" / f"{kind}.jsonl"


def _clean(v):
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def write_row(kind: str, row: dict):
    """Append ONE measurement row immediately and flush (resumability). JSON Lines, so rows of one kind
    may carry different columns."""
    with open(mpath(kind), "a") as f:
        f.write(json.dumps({k: _clean(v) for k, v in row.items()}, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_kind(kind: str) -> pd.DataFrame:
    p = mpath(kind)
    if not p.exists():
        return pd.DataFrame()
    rows = []
    for line in p.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:      # a row cut short by a crash: ignored, its unit is re-measured
            continue
    return pd.DataFrame(rows)


def unit_key(sig: str, kind: str, bs, rep) -> str:
    return f"{sig}|{kind}|{int(bs)}|{int(rep)}"


def done_units() -> set:
    out = set()
    for k in ("static", "timing", "energy", "profile", "overhead"):
        df = read_kind(k)
        if not df.empty and "unit" in df:
            out |= set(df["unit"].astype(str))
    return out


def apply_dry_run():
    STATE["dry_run"] = True
    CFG.update(gpu_batch_sizes=[1, 32], gpu_energy_batch_sizes=[1, 32], cpu_batch_sizes=[1, 8],
               static_mem_batch_sizes=[1, 8], profile_bs=8, profile_batches=3, overhead_bs=8, overhead_images=32,
               warmup_window_s=0.2, warmup_cap_s=1.0, min_run_time_s=0.2, latency_iters=20,
               energy_slice_s=0.25, energy_min_s=0.5, energy_step_s=0.25, energy_max_s=1.0,
               repeats=2, extra_repeats=1, cooldown_cap_s=1.0, energy_fixed_s=1.0)
    if STATE["protocol"] == "full":
        CFG.update(repeats=3, extra_repeats=0)


def apply_protocol(name: str):
    STATE["protocol"] = name
    if name == "full":
        CFG.update(config.EFFICIENCY_FULL)


def adopt_validation():
    """Use the energy minimum window chosen by validate_protocol.py (if it ran)."""
    p = eff_root() / "protocol_validation.json"
    if STATE["protocol"] == "adaptive" and not STATE["subdir"] and p.exists():
        v = json.loads(p.read_text())
        if v.get("energy_min_s"):
            CFG["energy_min_s"] = float(v["energy_min_s"])
            STATE["validation_file"] = str(p)


# ---------------------------------------------------------------------------
# Environment and run hygiene
# ---------------------------------------------------------------------------
def physical_cores() -> int:
    try:
        import psutil
        n = psutil.cpu_count(logical=False)
        if n:
            return int(n)
    except Exception:  # noqa: BLE001
        pass
    return max(1, (os.cpu_count() or 2) // 2)


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:  # noqa: BLE001
        pass
    return platform.processor() or platform.machine()


def other_gpu_processes():
    try:
        import pynvml
        pynvml.nvmlInit()
        out = []
        for i in range(pynvml.nvmlDeviceGetCount()):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            for fn in (pynvml.nvmlDeviceGetComputeRunningProcesses, pynvml.nvmlDeviceGetGraphicsRunningProcesses):
                try:
                    out += [(i, p.pid) for p in fn(h) if p.pid != os.getpid()]
                except Exception:  # noqa: BLE001
                    pass
        return out, ""
    except Exception as e:  # noqa: BLE001
        return [], f"could not query GPU processes: {e}"


def _smi(args):
    return subprocess.run(["sudo", "-n", "nvidia-smi"] + args, capture_output=True, text=True, timeout=30)


def exit_on_sigterm():
    """Turn a normal stop (SIGTERM, closed terminal) into SystemExit, so that `finally` blocks restore the clocks."""
    import signal
    for s in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, lambda *_: sys.exit(143))


def lock_clocks() -> dict:
    exit_on_sigterm()
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=clocks.max.sm", "--format=csv,noheader,nounits", "-i", "0"],
                           capture_output=True, text=True, timeout=30)
        mhz = int(q.stdout.strip().splitlines()[0])
        r1 = _smi(["-i", "0", "-pm", "1"])
        r2 = _smi(["-i", "0", "-lgc", f"{mhz},{mhz}"])
        if r1.returncode == 0 and r2.returncode == 0:
            return {"clocks_locked": True, "locked_sm_MHz": mhz}
        return {"clocks_locked": False, "clock_lock_error": (r1.stderr + r2.stderr).strip()[:300]}
    except Exception as e:  # noqa: BLE001
        return {"clocks_locked": False, "clock_lock_error": str(e)[:300]}


def unlock_clocks():
    try:
        _smi(["-i", "0", "-rgc"])
    except Exception:  # noqa: BLE001
        pass


def versions() -> dict:
    v = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
         "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None}
    for mod in ("timm", "torchao", "tensorrt", "codecarbon", "pynvml", "onnx", "numpy"):
        try:
            m = __import__(mod)
            v[mod] = getattr(m, "__version__", "?")
        except Exception:  # noqa: BLE001
            v[mod] = None
    return v


def env_info(clock: dict) -> dict:
    s = energy.get_session()
    return {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "hostname": platform.node(), "cpu_model": cpu_model(),
            "physical_cores": physical_cores(), "logical_cores": os.cpu_count(), **versions(), **s.info(), **clock,
            "gpu_name_torch": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "codecarbon_country_iso_config": config.ENERGY["codecarbon_country_iso"],
            "git_commit": artifacts.git_commit(), "protocol": STATE["protocol"], "efficiency_config": CFG,
            "protocol_validation_file": STATE["validation_file"]}


ROW_ENV_KEYS = ["gpu_name", "driver", "torch", "tensorrt", "clocks_locked"]


# ---------------------------------------------------------------------------
# Variants and signatures
# ---------------------------------------------------------------------------
def all_metas(datasets):
    metas = []
    for ds in datasets:
        metas += artifacts.list_metas(ds)
    metas = [m for m in metas if m["backend"] not in config.ACCURACY_ONLY_BACKENDS]   # simulated int4: never timed
    if not torch.cuda.is_available():     # local testing: GPU-only backends cannot load here
        metas = [m for m in metas if m["backend"] in ("torch_cpu", "torch_eager")]
    return metas


def variant_table(datasets, write: bool = True) -> pd.DataFrame:
    modes = CFG["eager_runtime_modes"] if torch.cuda.is_available() else []
    t = signature.assign(all_metas(datasets), modes)
    if write and not t.empty:
        t.drop(columns=["_dir", "measured_dir"]).to_csv(out_dir() / "signatures.csv", index=False)
    return t


def representatives(t: pd.DataFrame, only=None) -> pd.DataFrame:
    r = t[t["is_representative"]].copy()
    if only:
        r = r[r["signature"].isin(only)]
    return r.reset_index(drop=True)


def overhead_tasks(t: pd.DataFrame) -> pd.DataFrame:
    """Per dataset: fp32 torch_eager BASELINES only (one per source architecture and seed)."""
    if t.empty:
        return t
    b = t[(t["method_chain"] == "baseline") & (t["precision"] == "fp32") & (t["run_precision"] == "fp32")
          & (t["backend"] == "torch_eager")]
    return b.reset_index(drop=True)


def vfields(meta: dict, prec: str) -> dict:
    """The row identity of one (dataset, variant[, runtime mode]) without loading it (mirrors row_fields)."""
    mid = meta["model_id"] if prec == meta["precision"] else artifacts.make_model_id(
        meta["source_arch"], meta["method_chain"], prec, meta["backend"], meta.get("seed", 0))
    return {"model_id": mid, "dataset": meta["dataset"], "source_arch": meta.get("source_arch"),
            "method_chain": meta.get("method_chain"), "base_chain": artifacts.base_chain(meta.get("method_chain", "")),
            "precision": prec, "backend": meta["backend"], "requested_backend": meta.get("requested_backend", meta["backend"]),
            "fallback_reason": meta.get("fallback_reason", ""), "stored_dtype": meta.get("stored_dtype"),
            "compiled": "", "seed": meta.get("seed"), "params": meta.get("params"),
            "weight_bytes": meta.get("weight_bytes"), "engine_bytes": meta.get("engine_bytes"),
            "flops": meta.get("flops"), "flops_tool": meta.get("flops_tool", "FlopCounterMode"),
            "provenance": meta.get("provenance", "v2"), "backend_version": meta.get("backend_version", "")}


# ---------------------------------------------------------------------------
# Timing primitives (no metrics, no dataloader, pre-allocated inputs)
# ---------------------------------------------------------------------------
def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def timed_ms(fn, x, n: int, dev) -> float:
    if dev.type == "cuda":
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(n):
            fn(x)
        e.record()
        e.synchronize()
        return s.elapsed_time(e)
    t0 = time.perf_counter()
    for _ in range(n):
        fn(x)
    return (time.perf_counter() - t0) * 1e3


def iters_for(fn, x, seconds: float, dev) -> int:
    n = 1
    while True:
        ms = timed_ms(fn, x, n, dev)
        if ms >= 100 * seconds or ms >= 200:
            return max(1, int(math.ceil(n * seconds * 1e3 / max(ms, 1e-3))))
        n *= 2


def warmup(fn, x, dev) -> dict:
    """Until `warmup_consecutive` consecutive `warmup_window_s` windows agree within tolerance (cap)."""
    n = iters_for(fn, x, CFG["warmup_window_s"], dev)
    thr, t0 = [], time.perf_counter()
    while time.perf_counter() - t0 < CFG["warmup_cap_s"]:
        thr.append(n * x.shape[0] / (timed_ms(fn, x, n, dev) / 1e3))
        last = thr[-CFG["warmup_consecutive"]:]
        if len(last) == CFG["warmup_consecutive"] and (max(last) - min(last)) / np.mean(last) < CFG["warmup_tolerance"]:
            return {"warmup_s": time.perf_counter() - t0, "warmup_converged": True, "warmup_windows": len(thr)}
    return {"warmup_s": time.perf_counter() - t0, "warmup_converged": False, "warmup_windows": len(thr)}


def autorange(fn, x, n_threads: int) -> dict:
    from torch.utils import benchmark as tb   # synchronizes CUDA around each measurement
    m = tb.Timer(stmt="f(x)", globals={"f": fn, "x": x}, num_threads=n_threads).blocked_autorange(
        min_run_time=CFG["min_run_time_s"])
    bs = x.shape[0]
    return {"ms_per_batch": m.median * 1e3, "ms_per_batch_mean": m.mean * 1e3, "ms_per_batch_iqr": m.iqr * 1e3,
            "throughput_img_s": bs / m.median, "autorange_blocks": len(m.times),
            "autorange_number_per_block": m.number_per_run, "elapsed_s": float(sum(m.times) * m.number_per_run)}


def latency(fn, x, dev, iters: int) -> dict:
    ts = []
    for _ in range(iters):
        if dev.type == "cuda":
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(); fn(x); e.record(); e.synchronize()
            ts.append(s.elapsed_time(e))
        else:
            t0 = time.perf_counter(); fn(x); ts.append((time.perf_counter() - t0) * 1e3)
    a = np.asarray(ts)
    return {"latency_ms_p50": float(np.percentile(a, 50)), "latency_ms_p95": float(np.percentile(a, 95)),
            "latency_ms_p99": float(np.percentile(a, 99)), "latency_ms_mean": float(a.mean()), "latency_iters": iters}


def is_oom(e: Exception) -> bool:
    return isinstance(e, getattr(torch.cuda, "OutOfMemoryError", ())) or "out of memory" in str(e).lower() or "OOM" in str(e)


def make_input(lm, bs):
    return torch.randn(bs, 3, config.IMG_SIZE, config.IMG_SIZE, device=lm.device).to(lm.input_dtype)


def energy_measure(lm, x, domain: str, name: str, codecarbon: bool) -> dict:
    bs = x.shape[0]
    fixed = CFG.get("energy_fixed_s") if STATE["protocol"] == "full" else None
    return energy.sliced_energy(lambda: lm(x), bs, domain=domain, min_s=CFG["energy_min_s"],
                                step_s=CFG["energy_step_s"], max_s=CFG["energy_max_s"], slice_s=CFG["energy_slice_s"],
                                ci_rel=CFG["energy_ci_rel"], fixed_s=fixed, codecarbon=codecarbon, name=name)


# ---------------------------------------------------------------------------
# Measurements of one representative (signature)
# ---------------------------------------------------------------------------
def measure_static(lm, sig: str) -> dict:
    r = {"unit": unit_key(sig, "static", 0, -1), "signature": sig, "measured_model_id": lm.model_id,
         "measured_on_dataset": lm.meta["dataset"]}
    if lm.backend_name == "tensorrt":
        eng = getattr(lm._fn, "engine", None)
        for attr in ("device_memory_size_v2", "device_memory_size"):
            if eng is not None and hasattr(eng, attr):
                r["trt_device_memory_bytes"] = int(getattr(eng, attr))
                break
    if lm.device.type == "cuda":
        for bs in CFG["static_mem_batch_sizes"]:
            try:
                torch.cuda.empty_cache()
                x = make_input(lm, bs)
                sync(lm.device)
                torch.cuda.reset_peak_memory_stats(lm.device)
                base = torch.cuda.memory_allocated(lm.device)
                lm(x)
                sync(lm.device)
                r[f"peak_activation_MB_bs{bs}"] = (torch.cuda.max_memory_allocated(lm.device) - base) / 2 ** 20
                r[f"peak_allocated_MB_bs{bs}"] = torch.cuda.max_memory_allocated(lm.device) / 2 ** 20
                r[f"memory_reserved_MB_bs{bs}"] = torch.cuda.memory_reserved(lm.device) / 2 ** 20
                if lm.backend_name == "tensorrt":
                    # TensorRT allocates outside PyTorch: PyTorch's peak would only show the input tensor. The
                    # engine reserves activations for max_batch, so this hardly depends on bs.
                    trt_b = lm._fn.device_memory_bytes()
                    r[f"trt_memory_MB_bs{bs}"] = trt_b / 2 ** 20
                    r[f"device_memory_MB_bs{bs}"] = (trt_b + torch.cuda.max_memory_allocated(lm.device)) / 2 ** 20
                    r["memory_source"] = "TensorRT allocations (NVML-level delta) + PyTorch input/output tensors"
                    r[f"peak_activation_MB_bs{bs}"] = r[f"peak_allocated_MB_bs{bs}"] = math.nan
                else:
                    r[f"device_memory_MB_bs{bs}"] = r[f"peak_allocated_MB_bs{bs}"]
                    r["memory_source"] = "PyTorch peak allocated"
                del x
            except Exception as e:  # noqa: BLE001
                if not is_oom(e):
                    raise
                r[f"peak_activation_MB_bs{bs}"] = math.nan
    return r


def gpu_busy_fraction(lm, bs, n_batches: int, trace_path: Path) -> dict:
    from torch.profiler import ProfilerActivity, profile
    x = make_input(lm, bs)
    for _ in range(3):
        lm(x)
    sync(lm.device)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        t0 = time.perf_counter()
        for _ in range(n_batches):
            lm(x)
        sync(lm.device)
        wall_us = (time.perf_counter() - t0) * 1e6
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    prof.export_chrome_trace(str(trace_path))
    iv = []
    for ev in prof.events():
        if getattr(ev, "device_type", None) == torch.autograd.DeviceType.CUDA:
            tr = ev.time_range
            iv.append((tr.start, tr.end))
    iv.sort()
    busy, cur = 0.0, None
    for s, e in iv:
        if cur is None or s > cur[1]:
            if cur:
                busy += cur[1] - cur[0]
            cur = [s, e]
        else:
            cur[1] = max(cur[1], e)
    if cur:
        busy += cur[1] - cur[0]
    frac = busy / wall_us if wall_us > 0 and iv else math.nan
    return {"profile_bs": bs, "profile_batches": n_batches,
            "gpu_busy_frac": min(frac, 1.0) if math.isfinite(frac) else math.nan,
            "gpu_idle_frac": 1 - min(frac, 1.0) if math.isfinite(frac) else math.nan, "trace": str(trace_path)}


def plan_sizes(backend: str):
    """(timing sizes, energy sizes, energy domain). torch_eager on a machine without CUDA (local testing
    only) keeps the GPU sizes so the downstream analysis sees the same batch sizes."""
    if backend == "torch_cpu":
        return CFG["cpu_batch_sizes"], CFG["cpu_batch_sizes"], "cpu"
    return CFG["gpu_batch_sizes"], CFG["gpu_energy_batch_sizes"], "gpu" if torch.cuda.is_available() else "cpu"


def sig_units(row, rep: int, timing_energy_only: bool = False) -> list:
    sizes, e_sizes, _ = plan_sizes(row["backend"])
    u = [unit_key(row["signature"], "timing", b, rep) for b in sizes]
    u += [unit_key(row["signature"], "energy", b, rep) for b in e_sizes]
    if rep == 0 and torch.cuda.is_available() and row["backend"] != "torch_cpu" and not timing_energy_only:
        u.append(unit_key(row["signature"], "profile", CFG["profile_bs"], 0))
    return u


def bench_signature(lm, sig: str, rep: int, base: dict, done: set):
    """timing (+latency) and energy for every configured bs; one row per unit, written immediately."""
    cuda = lm.device.type == "cuda"
    sizes, e_sizes, domain = plan_sizes(lm.backend_name)
    if cuda:
        n_th = torch.get_num_threads()
    else:                                 # torch_cpu: all physical cores
        n_th = physical_cores()
        torch.set_num_threads(n_th)
    base = {**base, "threads": n_th, "energy_domain": domain}
    sess = energy.get_session()
    for bs in sizes:
        tk, ek = unit_key(sig, "timing", bs, rep), unit_key(sig, "energy", bs, rep)
        need_e = bs in e_sizes and ek not in done
        if tk in done and not need_e:
            continue
        if lm.backend_name == "tensorrt" and bs > config.TRT["max_batch"]:
            write_row("timing", {**base, "unit": tk, "batch_size": bs, "skipped": "above TensorRT max_batch"})
            continue
        try:
            x = make_input(lm, bs)
            w = warmup(lm, x, lm.device)
            if tk not in done:
                r = {**base, "unit": tk, "batch_size": bs, **w, **autorange(lm, x, n_th)}
                if bs == 1:
                    r.update(latency(lm, x, lm.device, CFG["latency_iters"]))
                write_row("timing", r)
            if need_e:
                if domain == "cpu" and not sess.rapl.ok and not STATE["dry_run"]:
                    write_row("energy", {**base, "unit": ek, "batch_size": bs, "energy_stop_reason": "rapl_unavailable"})
                else:
                    cc = rep == 0 and bs in (config.PARITY["ref_batch_size_gpu"], config.PARITY["ref_batch_size_cpu"])
                    er = energy_measure(lm, x, domain, f"eff:{sig}:bs{bs}", codecarbon=cc and config.ENERGY["codecarbon"])
                    write_row("energy", {**base, "unit": ek, "batch_size": bs, "energy_min_s": CFG["energy_min_s"], **er,
                                         "cc_gCO2": (er.get("cc_emissions_kg") or math.nan) * 1000.0})
            del x
        except Exception as e:  # noqa: BLE001
            if not is_oom(e):
                raise
            if cuda:
                torch.cuda.empty_cache()
            for b2 in [b for b in sizes if b >= bs]:
                write_row("timing", {**base, "unit": unit_key(sig, "timing", b2, rep), "batch_size": b2, "skipped": "OOM"})
            break


def overhead_row(lm, ds: str, rep: int, base: dict) -> dict:
    """End-to-end (cached uint8 -> device -> normalize -> model) and H2D on the first N test images."""
    bs, n_img = CFG["overhead_bs"], CFG["overhead_images"]
    x_u8, labels = data.cached_split(ds, "test")
    n_img = min(n_img, len(labels))
    sub_x, sub_y = x_u8[:n_img], labels[:n_img]
    r = {**base, "batch_size": bs, "overhead_images": n_img}
    pinned = [sub_x[i:i + bs] for i in range(0, n_img, bs)]
    if lm.device.type == "cuda":
        pinned = [b.pin_memory() for b in pinned]
    for b in pinned[:2]:
        b.to(lm.device, non_blocking=True)
    sync(lm.device)
    t0 = time.perf_counter()
    for b in pinned:
        b.to(lm.device, non_blocking=True)
    sync(lm.device)
    h2d = time.perf_counter() - t0
    r.update(h2d_s=h2d, h2d_ms_per_batch=h2d / len(pinned) * 1e3, h2d_GBps=sum(b.numel() for b in pinned) / h2d / 1e9)
    it = data.iter_cached(ds, "test", bs, lm.device, lm.input_dtype, x_u8=sub_x, labels=sub_y)
    lm(next(it)[0])                           # first batch: warm the pipeline (not timed)
    sync(lm.device)
    t0, n = time.perf_counter(), 0
    for xb, _ in data.iter_cached(ds, "test", bs, lm.device, lm.input_dtype, x_u8=sub_x, labels=sub_y):
        lm(xb)
        n += xb.shape[0]
    sync(lm.device)
    e2e = time.perf_counter() - t0
    r.update(cached_e2e_s=e2e, cached_e2e_img_s=n / e2e if e2e else math.nan,
             h2d_frac_of_e2e=h2d / e2e if e2e else math.nan)
    return r


# ---------------------------------------------------------------------------
# Workers (each a fresh process)
# ---------------------------------------------------------------------------
def _log_idle(rep: int, logged: list):
    s = energy.get_session()
    for i in range(len(logged), len(s.idle_log)):
        write_row("idle", {**s.idle_log[i], "rep": rep, "pid": os.getpid()})
        logged.append(i)


def load_lm(row):
    return backends.load(row["measured_dir"], precision=row["run_precision"])


def log_error(kind: str, row, e: Exception):
    import traceback
    print(f"  FAILED {kind} {row['model_id']} ({row['dataset']}):\n{traceback.format_exc()}", flush=True)
    write_row("errors", {"kind": kind, "model_id": row["model_id"], "dataset": row["dataset"], "signature": row["signature"],
                         "run_id": os.environ.get("MEDCOMP_BENCH_RUN", ""), "error": repr(e)[:500]})
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def worker_static(args):
    t = variant_table(args.datasets, write=False)
    done = done_units()
    for _, row in representatives(t, args.only).iterrows():
        if unit_key(row["signature"], "static", 0, -1) in done:
            continue
        try:
            lm = load_lm(row)
            write_row("static", measure_static(lm, row["signature"]))
            del lm
        except backends.BackendUnavailable as e:
            print(f"  skip {row['measured_model_id']}: {e}")
        except Exception as e:  # noqa: BLE001 - one broken model must not stop the other measurements
            log_error("static", row, e)


def worker_repeat(args, rep: int, env: dict):
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    t = variant_table(args.datasets, write=False)
    reps = representatives(t, args.only)
    tasks = [("sig", r) for _, r in reps.iterrows()]
    if not args.only and not args.timing_energy_only:
        tasks += [("overhead", r) for _, r in overhead_tasks(t).iterrows()]
    order = np.random.default_rng(config.EVAL_SEED + rep).permutation(len(tasks))
    done = done_units()
    sess, logged = energy.get_session(), []
    _log_idle(rep, logged)
    env_cols = {k: env.get(k) for k in ROW_ENV_KEYS}
    for pos, i in enumerate(order):
        kind, row = tasks[i]
        sig = row["signature"]
        if kind == "overhead":
            key = unit_key(f"{row['dataset']}/{row['model_id']}", "overhead", CFG["overhead_bs"], rep)
            if key in done:
                continue
        else:
            if all(u in done for u in sig_units(row, rep, args.timing_energy_only)):
                continue
        try:
            lm = backends.load(row["_dir"]) if kind == "overhead" else load_lm(row)
        except backends.BackendUnavailable as e:
            print(f"  skip {row['model_id']}: {e}")
            continue
        except Exception as e:  # noqa: BLE001
            log_error(kind, row, e)
            continue
        try:
            if sess.maybe_refresh_idle(CFG["idle_refresh_min"]):
                _log_idle(rep, logged)
            cool = sess.cooldown(CFG["cooldown_delta_C"], CFG["cooldown_cap_s"]) if lm.device.type == "cuda" else {}
            base = {**lm.row_fields(), "signature": sig, "measured_on_dataset": lm.meta["dataset"],
                    "measured_model_id": lm.model_id, "rep": rep, "order": pos, "protocol": STATE["protocol"],
                    **env_cols, "idle_gpu_W": sess.idle_gpu_W, "idle_cpu_W": sess.idle_cpu_W, **cool}
            print(f"[rep {rep}] {pos + 1}/{len(order)} [progress] {kind} {lm.model_id} ({row['dataset']})", flush=True)
            if kind == "overhead":
                write_row("overhead", {**overhead_row(lm, row["dataset"], rep, base), "unit": key})
            else:
                bench_signature(lm, sig, rep, base, done)
                pk = unit_key(sig, "profile", CFG["profile_bs"], 0)
                if rep == 0 and lm.device.type == "cuda" and pk not in done and not args.timing_energy_only:
                    try:
                        tr = out_dir() / "traces" / f"{sig.replace(':', '_')}_bs{CFG['profile_bs']}.json"
                        write_row("profile", {**base, "unit": pk, **gpu_busy_fraction(lm, CFG["profile_bs"],
                                                                                    CFG["profile_batches"], tr)})
                    except Exception as e:  # noqa: BLE001
                        write_row("profile", {**base, "unit": pk, "profile_error": repr(e)[:200]})
        except Exception as e:  # noqa: BLE001 - logged; the run ends with a nonzero exit code
            log_error(kind, row, e)
        finally:
            del lm
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    _log_idle(rep, logged)


# ---------------------------------------------------------------------------
# Analysis: CV check, mapping to every (dataset, variant), summaries
# ---------------------------------------------------------------------------
# memory-controller utilization, clocks, temperature and power during each energy window
TELEMETRY_COLS = [f"telem_{c}_{a}" for c, aggs in (("mem_bw_util_pct", ("mean", "max")), ("gpu_util_pct", ("mean",)),
    ("sm_clock_MHz", ("mean", "min")), ("mem_clock_MHz", ("mean", "min")), ("temp_C", ("mean", "max")),
    ("power_W", ("mean",))) for a in aggs] + ["throttled_frac"]
GROUP = ["dataset", "model_id", "compiled", "threads", "batch_size"]   # model ids repeat across datasets


def high_cv_signatures() -> list:
    """Signatures whose CV across repeats exceeds the threshold (throughput or idle-subtracted energy)."""
    bad = set()
    for kind, col in (("timing", "throughput_img_s"), ("energy", "energy_per_image_J")):
        df = read_kind(kind)
        if df.empty or col not in df:
            continue
        df = df.assign(v=pd.to_numeric(df[col], errors="coerce")).dropna(subset=["v"])
        g = df.groupby(["signature", "batch_size"])["v"]
        cv = g.std() / g.mean().abs()
        n = g.size()
        bad |= set(cv[(cv > CFG["cv_threshold"]) & (n >= 2)].index.get_level_values(0))
    return sorted(bad)


def nearest_idle(e: pd.DataFrame) -> pd.DataFrame:
    """Re-subtract idle power using the idle measurement nearest in time to each window."""
    idle = read_kind("idle")
    if e.empty or idle.empty or "t_mid_epoch" not in e:
        return e
    t = idle["t_epoch"].to_numpy()
    j = np.abs(e["t_mid_epoch"].to_numpy()[:, None] - t[None, :]).argmin(axis=1)
    col = np.where(e["energy_domain"].eq("cpu"), idle["idle_cpu_W"].to_numpy()[j], idle["idle_gpu_W"].to_numpy()[j])
    e = e.copy()
    e["energy_per_image_J_session_idle"] = e.get("energy_per_image_J")
    e["idle_W_nearest"] = col
    e["idle_age_min"] = np.abs(e["t_mid_epoch"].to_numpy() - t[j]) / 60.0
    e["energy_J"] = e["energy_J_raw"] - col * e["window_s"]
    e["energy_per_image_J"] = e["energy_J"] / e["images"]
    return e


def expand(df: pd.DataFrame, t: pd.DataFrame, metas: dict) -> pd.DataFrame:
    """Map signature-keyed rows to every (dataset, variant) sharing the signature."""
    if df.empty or t.empty:
        return df
    ident = list(vfields(next(iter(metas.values())), "fp32").keys()) + ["device"]
    rows = []
    for _, v in t.iterrows():
        m = metas[(v["dataset"], v["model_id"])]
        f = vfields(m, v["run_precision"])
        rows.append({**f, "signature": v["signature"]})
    vt = pd.DataFrame(rows)
    keep = [c for c in df.columns if c not in ident or c in ("compiled",)]
    out = vt.merge(df[[c for c in keep if c != "compiled"]], on="signature", how="inner")
    out["compiled"] = ""
    out["device"] = np.where(out["backend"] == "torch_cpu", "cpu", "cuda" if torch.cuda.is_available() else "cpu")
    out["mapped"] = (out["dataset"] != out["measured_on_dataset"]) | (out["model_id"] != out["measured_model_id"])
    return out


def summarize(df: pd.DataFrame, value_cols, group=GROUP) -> pd.DataFrame:
    keep = ["source_arch", "method_chain", "base_chain", "precision", "backend", "device", "seed", "signature",
            "measured_on_dataset", "measured_model_id"]
    out = []
    if df.empty:
        return pd.DataFrame()
    for key, g in df.groupby(group, dropna=False):
        r = dict(zip(group, key))
        for c in keep:
            if c in g:
                r[c] = g[c].iloc[0]
        r["n_reps"] = g["rep"].nunique() if "rep" in g else 1
        for c in value_cols:
            if c in g:
                r.update(stats.describe_prefixed(pd.to_numeric(g[c], errors="coerce"), c))
        out.append(r)
    return pd.DataFrame(out)


def saturation(timing: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, mid, comp, th, rep), g in timing.groupby(["dataset", "model_id", "compiled", "threads", "rep"], dropna=False):
        g = g.dropna(subset=["throughput_img_s"])
        if g.empty:
            continue
        mx = g["throughput_img_s"].max()
        sat_bs = int(g.loc[g["throughput_img_s"] >= CFG["saturation_frac"] * mx, "batch_size"].min())
        rows.append({"model_id": mid, "compiled": comp, "threads": th, "rep": rep, "dataset": ds,
                     "signature": g["signature"].iloc[0], "measured_on_dataset": g["measured_on_dataset"].iloc[0],
                     "saturation_throughput_img_s": mx, "saturation_batch_size": sat_bs})
    s = pd.DataFrame(rows)
    if s.empty:
        return s
    return summarize(s, ["saturation_throughput_img_s", "saturation_batch_size"], ["dataset", "model_id", "compiled", "threads"])


def comparisons(df: pd.DataFrame, metas: dict, metric: str, kind: str) -> list:
    """Welch tests per (model, reference, bs). Reference rules (review 5.7 / 2.7):
      within_backend:  same source model chain, same backend, fp32 precision
      compression:     the model's baseline (and the student-arch baseline for KD) at the same precision+backend
      cross-backend:   torch_eager fp32 of the same chain (labelled; never mixed with the above)
    Two variants that share a signature were measured once, so their comparison is trivially 1.0 and is
    labelled same_signature=True."""
    out = []
    ids = set(df["model_id"])
    for mid in ids:
        m = metas.get(mid)
        if m is None:
            continue
        refs = []
        same_chain = [x for x in metas.values() if x["dataset"] == m["dataset"] and x["source_arch"] == m["source_arch"]
                      and artifacts.base_chain(x["method_chain"]) == artifacts.base_chain(m["method_chain"]) and x["seed"] == m["seed"]]
        if m["precision"] != "fp32":
            refs += [("within_backend", x["model_id"]) for x in same_chain if x["backend"] == m["backend"] and x["precision"] == "fp32"]
        for k, ref_base in artifacts.references(m):
            if k == "fp32_source":
                continue
            rb = metas.get(ref_base)
            if rb is None:
                continue
            refs += [("compression_" + k, x["model_id"]) for x in metas.values()
                     if x["dataset"] == m["dataset"] and x["source_arch"] == rb["source_arch"] and x["seed"] == rb["seed"]
                     and artifacts.base_chain(x["method_chain"]) == artifacts.base_chain(rb["method_chain"])
                     and x["backend"] == m["backend"] and x["precision"] == m["precision"]]
        if not (m["backend"] == "torch_eager" and m["precision"] == "fp32"):
            refs += [("cross-backend", x["model_id"]) for x in same_chain if x["backend"] == "torch_eager" and x["precision"] == "fp32"
                     and x["backend"] != m["backend"]]
        for ctype, ref in refs:
            if ref == mid or ref not in ids:
                continue
            a_all, b_all = df[df["model_id"] == mid], df[df["model_id"] == ref]
            for (bs, th), a in a_all.groupby(["batch_size", "threads"]):
                b = b_all[(b_all["batch_size"] == bs) & (b_all["threads"] == th)]
                if b.empty:
                    continue
                va, vb = pd.to_numeric(a[metric], errors="coerce"), pd.to_numeric(b[metric], errors="coerce")
                w = stats.welch_t(va, vb)
                out.append({"dataset": m["dataset"], "model_id": mid, "reference": ref, "comparison_type": ctype,
                            "measurement": kind, "metric": metric, "batch_size": bs, "threads": th,
                            "same_signature": a["signature"].iloc[0] == b["signature"].iloc[0],
                            "mean": va.mean(), "ref_mean": vb.mean(), "ratio": va.mean() / vb.mean() if vb.mean() else math.nan,
                            "n": va.notna().sum(), "n_ref": vb.notna().sum(), **{f"welch_{k}": v for k, v in w.items()}})
    return out


def measurement_summary() -> pd.DataFrame:
    """Signature-level medians (what validate_protocol.py compares)."""
    out = []
    for kind, cols in (("timing", ["throughput_img_s", "latency_ms_p50", "latency_ms_p95"]),
                       ("energy", ["energy_per_image_J", "energy_per_image_J_raw", "window_s", "energy_ci_halfwidth_rel"])):
        df = read_kind(kind)
        if df.empty:
            continue
        if kind == "energy":
            df = nearest_idle(df)
        for (sig, bs), g in df.groupby(["signature", "batch_size"]):
            r = {"signature": sig, "kind": kind, "batch_size": bs, "measured_model_id": g["measured_model_id"].iloc[0],
                 "n_reps": g["rep"].nunique()}
            for c in cols:
                if c in g:
                    v = pd.to_numeric(g[c], errors="coerce")
                    r[f"{c}_median"], r[f"{c}_mean"] = v.median(), v.mean()
                    r[f"{c}_cv"] = v.std() / abs(v.mean()) if v.mean() else math.nan
            out.append(r)
    return pd.DataFrame(out)


def analyze(datasets):
    d = out_dir()
    raw = {k: read_kind(k) for k in KINDS}
    measurement_summary().to_csv(d / "measurement_summary.csv", index=False)
    if STATE["subdir"]:                 # validation runs only need the signature-level summary
        print(f"analysis written to {d}")
        return
    metas_l = []
    for ds in datasets:
        metas_l += artifacts.list_metas(ds)
    metas = {(m["dataset"], m["model_id"]): m for m in metas_l}
    t = variant_table(datasets)
    if t.empty:
        print("[efficiency] no artifacts")
        return
    if not raw["energy"].empty:
        raw["energy"] = nearest_idle(raw["energy"])
    mapped = {}
    for k in ("static", "timing", "energy", "profile"):
        mapped[k] = expand(raw[k], t, metas)
    # static: per-variant identity (params / weight bytes / FLOPs from its own meta) + the signature's memory
    st = mapped["static"]
    if st.empty:
        st = pd.DataFrame([{**vfields(metas[(v["dataset"], v["model_id"])], v["run_precision"]), "signature": v["signature"]}
                           for _, v in t.iterrows()])
    st.to_csv(d / "static_metrics.csv", index=False)
    for k in ("timing", "energy", "profile"):
        mapped[k].to_csv(d / f"{k}.csv", index=False)
    o = raw["overhead"]
    if not o.empty:
        o = o.assign(measured_on_dataset=o["dataset"], measured_model_id=o["model_id"], mapped=False)
    o.to_csv(d / "overhead.csv", index=False)

    tt, e, comps = mapped["timing"], mapped["energy"], []
    if not tt.empty:
        tt = tt[tt["skipped"].isna()] if "skipped" in tt else tt
        summarize(tt, ["throughput_img_s", "ms_per_batch", "latency_ms_p50", "latency_ms_p95", "latency_ms_p99", "warmup_s"]
                  ).to_csv(d / "timing_summary.csv", index=False)
        saturation(tt).to_csv(d / "saturation.csv", index=False)
        for ds, g in tt.groupby("dataset"):
            dm = {mid: m for (dd, mid), m in metas.items() if dd == ds}
            comps += comparisons(g, dm, "throughput_img_s", "timing")
            comps += comparisons(g[g["batch_size"] == 1], dm, "latency_ms_p50", "timing")
    if not e.empty:
        e = e[e["energy_per_image_J"].notna()] if "energy_per_image_J" in e else e
        summarize(e, ["energy_per_image_J", "energy_per_image_J_raw", "throughput_img_s", "window_s",
                      "energy_ci_halfwidth_rel", "cc_energy_kWh", "cc_gCO2", "cc_carbon_intensity_g_per_kWh",
                      *[c for c in TELEMETRY_COLS if c in e]]
                  ).to_csv(d / "energy_summary.csv", index=False)
        for ds, g in e.groupby("dataset"):
            dm = {mid: m for (dd, mid), m in metas.items() if dd == ds}
            comps += comparisons(g, dm, "energy_per_image_J", "energy")
    if not mapped["profile"].empty:
        summarize(mapped["profile"], ["gpu_busy_frac", "gpu_idle_frac"], ["dataset", "model_id", "compiled"]
                  ).to_csv(d / "profile_summary.csv", index=False)
    if not o.empty:
        summarize(o, ["h2d_ms_per_batch", "h2d_frac_of_e2e", "cached_e2e_img_s"], ["dataset", "model_id", "batch_size"]
                  ).to_csv(d / "overhead_summary.csv", index=False)
    c = pd.DataFrame(comps)
    if not c.empty:
        c["p_holm"] = np.nan
        for _, idx in c.groupby(["dataset", "comparison_type", "metric"]).groups.items():   # Holm per dataset x family
            c.loc[idx, "p_holm"] = stats.holm(c.loc[idx, "welch_p"].values)
    c.to_csv(d / "comparisons.csv", index=False)
    envp = d / "env.json"
    if envp.exists() and not raw["energy"].empty and "cc_status" in raw["energy"]:
        env = json.loads(envp.read_text())
        ok = raw["energy"][raw["energy"]["cc_status"] == "ok"]
        if not ok.empty:
            env.update(codecarbon_country=str(ok["cc_country"].iloc[0]), codecarbon_region=str(ok["cc_region"].iloc[0]),
                       codecarbon_carbon_intensity_g_per_kWh_median=float(ok["cc_carbon_intensity_g_per_kWh"].median()),
                       codecarbon_cpu_mode=str(ok["cc_cpu_mode"].iloc[0]))
            envp.write_text(json.dumps(env, indent=2, default=str))
    n_sig = t["signature"].nunique()
    print(f"[efficiency] {len(t)} (dataset, variant) rows from {n_sig} unique signatures -> {d}")


# ---------------------------------------------------------------------------
# Prepare and plan
# ---------------------------------------------------------------------------
def prepare(datasets):
    """Build every derived variant (TensorRT engines, INT8 calibrations, torchao) before benchmarking."""
    from shared import quantize
    status = []
    for ds in datasets:
        for m in artifacts.list_metas(ds):
            if m["precision"] == "fp32" and m["backend"] == "torch_eager":
                print(f"[prepare] {ds} {m['model_id']}", flush=True)
                _, st = quantize.make_variants(m["_dir"])
                status += [{"dataset": ds, **s} for s in st]
    pd.DataFrame(status).to_csv(out_dir() / "prepare_status.csv", index=False)
    t = variant_table(datasets)
    print(f"[prepare] {len(t)} (dataset, variant) rows, {t['signature'].nunique() if not t.empty else 0} unique "
          f"signatures -> {out_dir() / 'signatures.csv'}")


# Seconds per unit (typical, low, high), used only for the GPU-hour estimate (--plan, RERUN_PLAN.md).
TIME_MODEL = dict(load=(5, 2, 15), cooldown=(10, 0, 60), warmup=(3, 1, 10), autorange=(2.5, 2.2, 3.5),
                  latency_gpu=(1, 0.5, 3), latency_cpu=(10, 3, 40), energy_extra=(5, 0, 20), static=(10, 5, 20),
                  profile=(10, 5, 30), overhead=(8, 4, 20), idle=(30, 30, 30))


def estimate_hours(n_gpu_sig: int, n_cpu_sig: int, n_overhead: int, cfg: dict, repeats_eff: float,
                   fixed_energy_s: float = None) -> dict:
    out = {}
    for i, name in enumerate(("typical", "low", "high")):
        T = {k: v[i] for k, v in TIME_MODEL.items()}
        e_win = fixed_energy_s if fixed_energy_s else cfg["energy_min_s"] + T["energy_extra"]
        e_win = min(e_win, fixed_energy_s or cfg["energy_max_s"])
        warm = min(T["warmup"], cfg["warmup_cap_s"])
        aut = T["autorange"] * cfg["min_run_time_s"] / 2.0
        gpu = (T["load"] + T["cooldown"] + len(cfg["gpu_batch_sizes"]) * (warm + aut) + T["latency_gpu"]
               + len(cfg["gpu_energy_batch_sizes"]) * e_win)
        cpu = T["load"] + len(cfg["cpu_batch_sizes"]) * (warm + aut + e_win) + T["latency_cpu"]
        per_rep = n_gpu_sig * gpu + n_cpu_sig * cpu + n_overhead * T["overhead"] + T["idle"]
        per_rep += T["idle"] * (per_rep / 3600.0)                     # hourly idle re-measurement
        once = n_gpu_sig * (T["static"] + T["profile"])
        out[name] = round((per_rep * repeats_eff + once) / 3600.0, 1)
    return out


def planned_table() -> pd.DataFrame:
    """The variant list implied by config (before any model exists), with PREDICTED signatures:
    ResNet-50 baseline/baseline_ft share one body; CNN pruning, pruning_kd and kd at one ratio share one body
    in every dataset (shared/rounding.py widths per stage, data-independent); ViT baseline/baseline_ft
    share the architecture's body and a KD student shares its student architecture's body; ViT pruning keeps
    a data-dependent number of units per layer (rounded, so a few shapes may coincide), so each (dataset, arch, ratio, seed) is its own body.
    After --prepare, signatures.csv (computed from real shapes) replaces this prediction."""
    short = lambda a: a.replace("_patch16_224", "")  # noqa: E731
    variants = [("fp32", "torch_eager", "fp32")] + [(p, "torch_eager", "fp32") for p in CFG["eager_runtime_modes"]]
    rows = []
    for ds in config.DATASETS:
        for seed in config.TRAIN_SEEDS:
            src = [("resnet", "resnet50", "baseline", "resnet50"), ("resnet", "resnet50", "baseline_ft", "resnet50")]
            src += [("resnet", "resnet50", f"{m}{r:g}", f"resnet50_r{r:g}") for r in config.PRUNE_RATIOS
                    for m in ("pruning", "pruning_kd", "kd")]
            for a in config.VIT_ARCHS:
                s = short(a)
                src += [("vit", s, "baseline", s), ("vit", s, "baseline_ft", s)]
                src += [("vit", s, f"pruning{r:g}", f"{s}_p{r:g}_{ds}_s{seed}") for r in config.PRUNE_RATIOS]
            src += [("vit", short(t), f"kd-{short(st)}", short(st)) for t, st in config.VIT_KD_PAIRS]
            for fam, arch, chain, body in src:
                fv = variants + [(p, b, p) for p, b, _ in config.variants_for(fam) if b not in config.ACCURACY_ONLY_BACKENDS]
                for run_p, be, stored in fv:
                    rows.append({"dataset": ds, "model_id": artifacts.make_model_id(arch, chain, stored, be, seed),
                                 "run_precision": run_p, "precision": stored, "backend": be, "family": fam,
                                 "method_chain": chain, "signature": f"{body}:{run_p}:{be}"})
    return pd.DataFrame(rows)


def plan(datasets, from_config: bool = False):
    p = out_dir() / "signatures.csv"
    src = "config (predicted)" if from_config or not p.exists() else str(p)
    t = planned_table() if src.startswith("config") else pd.read_csv(p)
    if t.empty:
        print("[plan] no variants")
        return {}
    sigs = t.drop_duplicates("signature")
    n_gpu = int((sigs["backend"] != "torch_cpu").sum())
    n_cpu = int((sigs["backend"] == "torch_cpu").sum())
    n_ovh = len(overhead_tasks(t))
    rep_eff = CFG["repeats"] + 0.2 * CFG["extra_repeats"]    # assumes ~20% of signatures need the extra repeats
    res = {"source": src, "variants": len(t), "stored_variants": int((t["run_precision"] == t["precision"]).sum()),
           "unique_signatures": int(sigs.shape[0]), "gpu_signatures": n_gpu, "cpu_signatures": n_cpu,
           "overhead_baselines": n_ovh,
           "main_gpu_hours": estimate_hours(n_gpu, n_cpu, n_ovh, CFG, rep_eff)}
    # validation: ~10 GPU signatures, adaptive (3 + extra repeats) and full (5 repeats, 60 s windows), + the
    # possible re-validation with a 20 s minimum window, + head-size check (4 archs x 2 heads x 3 alternations)
    nv = config.PROTOCOL_VALIDATION["n_variants"]
    full = {**CFG, **config.EFFICIENCY_FULL}
    a = estimate_hours(nv, 0, 0, CFG, rep_eff)
    f = estimate_hours(nv, 0, 0, full, full["repeats"], fixed_energy_s=full["energy_fixed_s"])
    a2 = estimate_hours(nv, 0, 0, {**CFG, "energy_min_s": config.PROTOCOL_VALIDATION["fallback_energy_min_s"]}, rep_eff)
    head_h = 4 * 2 * 3 * (60 + 2 * 3 + 15) / 3600.0
    res["validation_gpu_hours"] = {k: round(a[k] + f[k] + head_h, 1) for k in a}
    res["revalidation_gpu_hours_if_needed"] = a2
    res["by_backend"] = t.drop_duplicates("signature").groupby(["backend", "run_precision"]).size().to_dict()
    res["by_backend"] = {f"{k[0]}/{k[1]}": int(v) for k, v in res["by_backend"].items()}
    print(json.dumps(res, indent=2))
    return res


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def run_worker(cmd, extra):
    subprocess.run(cmd + extra, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=config.DATASETS,
                    help="default: all four. A subset is for debugging only (the protocol is defined on all four)")
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--allow_shared", action="store_true", help="run even if other processes use the GPU")
    ap.add_argument("--lock_clocks", action="store_true", help="persistence mode + nvidia-smi -lgc (sudo -n)")
    ap.add_argument("--prepare", action="store_true", help="build all variants + signatures.csv, then exit")
    ap.add_argument("--signatures_only", action="store_true", help="write signatures.csv for the variants that exist, then exit")
    ap.add_argument("--plan", action="store_true", help="print variant/signature counts and GPU-hour estimate")
    ap.add_argument("--plan_from_config", action="store_true", help="--plan from config, ignoring signatures.csv")
    ap.add_argument("--analyze_only", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    # used by validate_protocol.py
    ap.add_argument("--protocol", default="adaptive", choices=["adaptive", "full"])
    ap.add_argument("--out_subdir", default="", help=argparse.SUPPRESS)
    ap.add_argument("--signatures_file", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--energy_min_s", type=float, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--timing_energy_only", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--_worker", choices=["static", "repeat"], help=argparse.SUPPRESS)
    ap.add_argument("--_rep", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--_only_file", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    apply_protocol(args.protocol)
    if args.dry_run:
        config.enable_dry_run()
        apply_dry_run()
    STATE["subdir"] = args.out_subdir
    adopt_validation()
    if args.energy_min_s:
        CFG["energy_min_s"] = args.energy_min_s
    only = None
    for f in (args.signatures_file, args._only_file):
        if f:
            s = set(json.loads(Path(f).read_text()))
            only = s if only is None else only & s
    args.only = sorted(only) if only is not None else None
    if sorted(args.datasets) != sorted(config.DATASETS) and not args.dry_run:
        print(f"[efficiency] WARNING: datasets {args.datasets} are a subset; the protocol is defined on all four")

    if args._worker:                                    # ---- fresh subprocess
        energy.init_session(dry_run=args.dry_run, idle_seconds=None if not args.dry_run else config.DRY_RUN_IDLE_SECONDS)
        env = json.loads((out_dir() / "env.json").read_text()) if (out_dir() / "env.json").exists() else {}
        if args._worker == "static":
            worker_static(args)
        else:
            worker_repeat(args, args._rep, env)
        return
    if args.prepare:
        return prepare(args.datasets)
    if args.signatures_only:
        t = variant_table(args.datasets)
        print(f"[signatures] {len(t)} rows, {t['signature'].nunique() if not t.empty else 0} unique -> {out_dir() / 'signatures.csv'}")
        return None
    if args.plan:
        return plan(args.datasets, args.plan_from_config)
    if args.analyze_only:
        return analyze(args.datasets)

    os.environ["MEDCOMP_BENCH_RUN"] = f"{int(time.time())}-{os.getpid()}"     # inherited by the workers
    if os.environ.get("MEDCOMP_FAIL_BENCH"):      # local test hook: prove that a benchmark failure repeats nothing else
        sys.exit("[efficiency] forced failure (MEDCOMP_FAIL_BENCH is set)")
    procs, err = other_gpu_processes()
    if procs and not args.allow_shared:
        sys.exit(f"Other processes are using the GPU {procs}; stop them or pass --allow_shared")
    if err:
        print(f"[hygiene] {err}")
    clock = lock_clocks() if args.lock_clocks else {"clocks_locked": False, "clock_lock_error": "not requested"}
    try:
        energy.init_session(idle_seconds=0)             # driver only reads device info; workers measure idle
        env = env_info(clock)
        env["other_gpu_processes_at_start"] = procs
        (out_dir() / "env.json").write_text(json.dumps(env, indent=2, default=str))
        t = variant_table(args.datasets)
        n_sig = t["signature"].nunique() if not t.empty else 0
        print(f"{len(t)} (dataset, variant) rows, {n_sig} unique signatures; env -> {out_dir() / 'env.json'}")
        passthru = [a for a in sys.argv[1:] if a not in ("--lock_clocks",)]
        cmd = [sys.executable, str(Path(__file__).resolve())] + passthru
        if not args.timing_energy_only:
            run_worker(cmd, ["--_worker", "static"])
        n_rep = args.repeats or CFG["repeats"]
        for rep in range(n_rep):
            print(f"===== repeat {rep} (fresh process) =====", flush=True)
            run_worker(cmd, ["--_worker", "repeat", "--_rep", str(rep)])
        for k in range(CFG["extra_repeats"]):
            bad = high_cv_signatures()
            if args.only is not None:
                bad = [b for b in bad if b in args.only]
            if not bad:
                break
            f = out_dir() / f"extra_repeat_{n_rep + k}.json"
            f.write_text(json.dumps(bad))
            print(f"===== extra repeat {n_rep + k}: {len(bad)} signatures with CV > {CFG['cv_threshold']:.0%} =====",
                  flush=True)
            run_worker(cmd, ["--_worker", "repeat", "--_rep", str(n_rep + k), "--_only_file", str(f)])
    finally:
        if clock.get("clocks_locked"):
            unlock_clocks()
    analyze(args.datasets)
    er = read_kind("errors")
    if not er.empty:
        er = er[er["run_id"].fillna("") == os.environ["MEDCOMP_BENCH_RUN"]]
    if len(er):
        sys.exit(f"[efficiency] {len(er)} measurements failed; everything else was measured and kept. "
                 f"Failed: {sorted(set(er['model_id']))[:10]}")


if __name__ == "__main__":
    main()
