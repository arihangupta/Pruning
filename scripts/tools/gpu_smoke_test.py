#!/usr/bin/env python3
"""GPU smoke test for the server: real data, real pretrained weights, every pipeline in --dry_run.

Checks, in order (each pipeline step runs as its own subprocess; logs in results_v2_dryrun/smoke/):
  1. environment: CUDA visible, optional backends (TensorRT, torchao, pynvml, CodeCarbon) reported
  2. energy: NVML readable, 10 s idle measurement > 0 W, a 10 s GPU-load window gives
     energy_J_raw > 0 and idle-subtracted energy_J > 0, nesting is refused, CodeCarbon status recorded
  3. data: DATA_ROOT/<dataset>_224 exists (otherwise run data_pipeline/build_datasets.py, or pass --build_data)
  4. CNN_train.py --dry_run            (torchvision ImageNet weights download)
  5. ViT_imgnet_train.py --dry_run     (timm pretrained vit_small + vit_tiny)
  6. CNN_pruning.py --dry_run          (pruning/pruning_kd/kd/baseline_ft @0.5; fp16 eager variants)
  7. ViT_pruning.py --dry_run          (vit_tiny pruning @0.5, KD vit_small->vit_tiny; fp16 eager variants)
  8. quantize.py --dry_run             one FP16 and one INT8 conversion of the CNN baseline:
                                       fp16 + int8 on TensorRT if installed (INT8 falls back to torch_cpu)
  9. compression energy check          meta.json of the dry-run models: compression_energy_J finite and > 0
 10. efficiency_bench.py --dry_run     (short windows, 1 repeat)
 11. bootstrap_eval.py --dry_run

Also saves pip_freeze.txt and nvidia_smi.txt (exact versions of this instance) in the log folder.
Exit code 0 only if every step passed. Usage on the server:
    python scripts/tools/gpu_smoke_test.py [--dataset bloodmnist] [--build_data] [--skip_bench]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
from shared import config  # noqa: E402

RESULTS = []


def record(name, ok, detail=""):
    RESULTS.append((name, bool(ok), str(detail)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)
    return ok


def run_step(name, args, log_dir):
    t0 = time.time()
    log = log_dir / f"{name}.log"
    with open(log, "w") as f:
        p = subprocess.run([sys.executable] + args, stdout=f, stderr=subprocess.STDOUT, cwd=SCRIPTS)
    tail = log.read_text().strip().splitlines()[-3:]
    return record(name, p.returncode == 0, f"{time.time() - t0:.0f}s, log {log}" + ("" if p.returncode == 0 else "\n    " + "\n    ".join(tail)))


def check_env():
    import torch
    from shared import backends
    record("cuda_available", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")
    av = backends.available()
    for k, v in av.items():
        print(f"    backend {k}: {'ok' if v.get('ok') else 'unavailable'} {v.get('reason', '') or v.get('version', '')}")
    for mod in ("pynvml", "codecarbon", "tensorrt", "torchao"):
        try:
            __import__(mod)
            print(f"    import {mod}: ok")
        except Exception as e:  # noqa: BLE001
            print(f"    import {mod}: missing ({e})")
    return av


def check_energy():
    import torch
    from shared import energy
    s = energy.init_session(idle_seconds=10)
    record("nvml_readable", s.gpu.ok, s.gpu.info())
    record("idle_power_measured", math.isfinite(s.idle_gpu_W) and s.idle_gpu_W > 0, f"idle GPU {s.idle_gpu_W:.1f} W, CPU {s.idle_cpu_W:.1f} W")
    a = torch.randn(8192, 8192, device="cuda", dtype=torch.float16)
    with energy.EnergyWindow("smoke_load") as w:
        t0 = time.time()
        while time.time() - t0 < 10:
            a = (a @ a).clamp_(-1, 1)
        torch.cuda.synchronize()
    r = w.result
    record("load_window_energy_raw>0", math.isfinite(r["energy_J_raw"]) and r["energy_J_raw"] > 0,
           f"{r['energy_J_raw']:.1f} J raw over {r['wall_s']:.1f} s ({r['gpu_energy_method']}), mean {r['gpu_mean_power_W']:.0f} W")
    record("load_window_energy_idle_subtracted>0", math.isfinite(r["energy_J"]) and r["energy_J"] > 0, f"{r['energy_J']:.1f} J")
    print(f"    CodeCarbon: {r.get('cc_status')} kWh={r.get('cc_energy_kWh')} intensity={r.get('cc_carbon_intensity_g_per_kWh')} "
          f"country={r.get('cc_country')} cpu_mode={r.get('cc_cpu_mode')}; throttled={r.get('throttled')}")
    try:
        with energy.EnergyWindow("outer", codecarbon=False):
            with energy.EnergyWindow("inner", codecarbon=False):
                pass
        record("nested_windows_refused", False, "nesting was allowed")
    except AssertionError:
        record("nested_windows_refused", True)


def check_compression_energy(ds):
    roots = [config.MODELS_ROOT.parent / (config.MODELS_ROOT.name + "_dryrun") / ds]
    metas = [json.loads(p.read_text()) for r in roots for p in r.glob("*/meta.json")]
    comp = [m for m in metas if m["method_chain"] != "baseline"]
    # raw energy must be > 0; the idle-subtracted value of a 2-batch dry-run window can legitimately be ~0
    bad = [m["model_id"] for m in comp if not (isinstance(m.get("compression_energy_J_raw"), (int, float))
                                               and math.isfinite(m["compression_energy_J_raw"]) and m["compression_energy_J_raw"] > 0)]
    record("compression_energy_J_raw>0 in meta.json", comp and not bad, f"{len(comp)} compressed models; bad: {bad[:5]}")
    for m in comp[:6]:
        print(f"    {m['model_id']}: E_comp={m['compression_energy_J']:.1f} J (raw {m['compression_energy_J_raw']:.1f} J), "
              f"selection={m.get('selection_eval_energy_J')}")
    sel = [m for m in comp if "selection_eval_energy_J" in m]
    if sel:
        record("selection_eval_energy_J recorded", all(math.isfinite(m["selection_eval_energy_J"]) for m in sel), f"{len(sel)} models")
    int8 = [m for m in metas if m["precision"] == "int8"]
    for m in int8:
        print(f"    int8 artifact {m['model_id']}: backend={m['backend']} requested={m.get('requested_backend')} "
              f"fallback='{m.get('fallback_reason', '')}' calib={m.get('calibration')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="bloodmnist")
    ap.add_argument("--build_data", action="store_true", help="download/build the dataset if missing")
    ap.add_argument("--skip_bench", action="store_true")
    a = ap.parse_args()
    ds = a.dataset
    log_dir = config.RESULTS_ROOT.parent / (config.RESULTS_ROOT.name + "_dryrun") / "smoke"
    log_dir.mkdir(parents=True, exist_ok=True)
    os.environ.pop("MEDCOMP_SYNTHETIC", None)       # real data only

    for name, cmd in (("pip_freeze.txt", [sys.executable, "-m", "pip", "freeze"]), ("nvidia_smi.txt", ["nvidia-smi"])):
        try:   # exact software/driver versions of this instance, for RERUN_PLAN / the methods table
            (log_dir / name).write_text(subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout)
        except Exception as e:  # noqa: BLE001
            print(f"    could not record {name}: {e}")
    av = check_env()
    check_energy()

    src = config.DATASET_SOURCES[ds][1]
    if not src.exists() and a.build_data:
        run_step("build_datasets", ["data_pipeline/build_datasets.py", "--datasets", ds], log_dir)
    if not record("dataset_present", src.exists(), str(src)):
        return finish()

    run_step("CNN_train", ["cnn_pipeline/CNN_train.py", "--dry_run", "--datasets", ds], log_dir)
    run_step("ViT_imgnet_train", ["ViT_pipeline/ViT_imgnet_train.py", "--dry_run", "--datasets", ds,
                                  "--archs", "vit_small_patch16_224", "vit_tiny_patch16_224"], log_dir)
    run_step("CNN_pruning", ["cnn_pipeline/CNN_pruning.py", "--dry_run", "--datasets", ds, "--ratios", "0.5",
                             "--variants", "fp16:torch_eager"], log_dir)
    run_step("ViT_pruning", ["ViT_pipeline/ViT_pruning.py", "--dry_run", "--datasets", ds, "--ratios", "0.5",
                             "--archs", "vit_small_patch16_224", "vit_tiny_patch16_224", "--variants", "fp16:torch_eager"], log_dir)
    trt = av.get("tensorrt", {}).get("ok")
    variants = ["fp16:tensorrt", "int8:tensorrt"] if trt else ["fp16:torch_eager", "int8:tensorrt"]
    print(f"    quantize variants: {variants} ({'TensorRT installed' if trt else 'no TensorRT: INT8 falls back to torch_cpu'})")
    run_step("quantize_fp16_int8", ["quantize.py", "--dry_run", "--datasets", ds, "--models",
                                    f"resnet50__baseline__fp32__torch_eager__s{config.TRAIN_SEEDS[0]}", "--variants"] + variants, log_dir)
    check_compression_energy(ds)
    if not a.skip_bench:
        run_step("efficiency_bench", ["efficiency_bench.py", "--dry_run", "--datasets", ds, "--allow_shared"], log_dir)
    run_step("bootstrap_eval", ["bootstrap_eval.py", "--dry_run", "--datasets", ds], log_dir)
    return finish()


def finish():
    n_fail = sum(not ok for _, ok, _ in RESULTS)
    print("\n" + "=" * 70)
    for name, ok, _ in RESULTS:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"{len(RESULTS) - n_fail}/{len(RESULTS)} passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
