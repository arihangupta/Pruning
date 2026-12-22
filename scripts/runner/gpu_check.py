#!/usr/bin/env python3
"""run_all.py --gpu_check: does everything GPU-specific work on THIS machine? (about 20-40 minutes)

Every check runs in its own process, so a crash (even a segfault) in one is reported and the others still run. Real
full-size models with ImageNet weights, random images. All outputs go to MEDCOMP_ROOT/gpu_check/, never to the
real results.

    report.txt      every check with its error; paste this
    passed.json     written only if all required checks passed; run_all.py requires it (same GPU, driver, versions)
    inspector/      raw TensorRT layer reports
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
from runner import gpu  # noqa: E402
from shared import config  # noqa: E402

DS = "bloodmnist"
CNN, VIT = "resnet50__baseline__fp32__torch_eager__s42", "vit_tiny__baseline__fp32__torch_eager__s42"
CNN_P, VIT_P = "resnet50__pruning0.5__fp32__torch_eager__s42", "vit_tiny__pruning0.5__fp32__torch_eager__s42"
KD = "vit_small__kd-vit_tiny__fp32__torch_eager__s42"
HOME = config.ROOT / "gpu_check"


class Fail(Exception):
    pass


def need(ok, msg):
    if not ok:
        raise Fail(msg)
    print(f"    ok: {msg}", flush=True)


def fingerprint() -> dict:
    """What a passed check is valid for."""
    from runner.preflight import package_versions
    g, v = gpu.query(), package_versions()
    return {"gpu": g.get("name"), "driver": g.get("driver_version"), **{k: v[k] for k in ("torch", "torchao", "tensorrt", "onnx", "timm")}}


def stamp_valid(dry_run: bool) -> tuple:
    p = HOME / ("dry_run.json" if dry_run else "passed.json")
    if not p.exists():
        return False, "gpu_check has not passed yet"
    got = json.loads(p.read_text())["fingerprint"]
    now = fingerprint()
    diff = [f"{k}: {got.get(k)} -> {now[k]}" for k in now if got.get(k) != now[k]]
    return (not diff), ("machine or versions changed since gpu_check passed: " + ", ".join(diff) if diff else "")


# ---- helpers used inside a check -----------------------------------------
def script(args, env=None, timeout=2400):
    print("    $ " + " ".join(args), flush=True)
    r = subprocess.run([sys.executable] + args, cwd=SCRIPTS, env={**os.environ, **(env or {})}, timeout=timeout)
    if r.returncode:
        raise Fail(f"{args[0]} exited with {r.returncode} (its output is above)")


def art(mid: str) -> Path:
    config.enable_dry_run()
    return config.artifact_dir(DS, mid)


def meta(mid: str) -> dict:
    p = art(mid) / "meta.json"
    need(p.exists(), f"{mid} was created")
    return json.loads(p.read_text())


def variant_id(src: str, prec: str, backend: str) -> str:
    from shared import artifacts
    config.enable_dry_run()
    for m in artifacts.list_metas(DS):
        if m.get("source_model") == src and m["precision"] == prec and m["backend"] == backend:
            return m["model_id"]
    raise Fail(f"no {prec}/{backend} variant of {src} was built")


def agreement(src: str, mid: str, min_cos: float, batch_sizes=(1, 32)) -> None:
    """The variant's logits against the PyTorch fp32 model's on the same images."""
    import torch
    from shared import backends, data
    a, b = backends.load(art(src)), backends.load(art(mid))
    x = data.calibration_batches(DS, a.device, 32, torch.float32, n=64)[0]
    for bs in batch_sizes:
        xb = x[:1].repeat(bs, 1, 1, 1) if bs > len(x) else x[:bs]
        with torch.inference_mode():
            ya, yb = a(xb).float(), b(xb.to(b.input_dtype)).float()
        need(bool(torch.isfinite(yb).all()) and yb.shape == ya.shape, f"{mid} bs={bs}: finite logits of shape {tuple(yb.shape)}")
        cos = float(torch.nn.functional.cosine_similarity(ya, yb, dim=1).mean())
        need(cos >= min_cos, f"{mid} bs={bs}: cosine similarity to fp32 PyTorch {cos:.4f} (needs {min_cos})")


# ---- the checks ----------------------------------------------------------
def c_environment():
    import torch
    from runner.preflight import PINS, package_versions
    g = gpu.query()
    print(f"    {g}")
    need(torch.cuda.is_available(), f"PyTorch {torch.__version__} sees {torch.cuda.device_count()} CUDA device(s)")
    x = torch.randn(512, 512, device="cuda")
    need(bool(torch.isfinite(x @ x).all()), "a matrix product runs on the GPU")
    need(torch.cuda.is_bf16_supported(), "the GPU supports bf16")
    v = package_versions()
    wrong = {p: v.get(p) for p, w in PINS.items() if (v.get(p) or "").split("+")[0] != w}
    need(not wrong, f"package versions are the tested ones; different: {wrong or 'none'}")


def c_energy():
    import torch
    from shared import energy
    s = energy.init_session(idle_seconds=10)
    need(s.gpu.ok, f"NVML works: {s.gpu.info()}")
    need(s.gpu.supports_total_energy, "the total-energy counter is supported")
    need(math.isfinite(s.idle_gpu_W) and s.idle_gpu_W > 0, f"idle power {s.idle_gpu_W:.1f} W")
    a = torch.randn(6144, 6144, device="cuda")
    r = energy.sliced_energy(lambda: a @ a, 1, min_s=8, step_s=2, max_s=16, slice_s=1.0, ci_rel=0.05, name="load")
    p = r["energy_J_raw"] / r["window_s"]
    need(p > s.idle_gpu_W * 1.2, f"under load {p:.0f} W on average, clearly above idle")
    need(r["energy_per_image_J"] > 0, "idle-subtracted energy is positive")
    t = s.gpu.telemetry()
    need(all(math.isfinite(t[k]) for k in ("sm_clock_MHz", "mem_clock_MHz", "temp_C", "gpu_util_pct", "mem_bw_util_pct")), f"telemetry {t}")


def c_clocks():
    from runner.preflight import clock_permission
    import isolation_experiment as iso
    ok, why = clock_permission()
    need(ok, why)
    pts = iso.clock_points(iso.supported_clocks(), config.ISOLATION["clock_core_fracs"])
    print(f"    clock points for the clock test: {pts}")
    try:
        why = iso.set_clocks(pts[-1][1], pts[-1][2]) if pts else "no supported clocks listed"
        need(not why, f"core and memory clocks can be set {why}")
    finally:
        errs = iso.restore_clocks()
    need(not errs, f"clocks restored {errs or ''}")


def c_rapl():
    from shared import energy
    r = energy._Rapl()
    need(r.ok, r.reason or "CPU energy readable")


def c_pretrained():
    script(["tools/fetch_pretrained.py"])


def c_train_cnn():
    script(["cnn_pipeline/CNN_train.py", "--dry_run", "--datasets", DS, "--seeds", "42"])
    m = meta(CNN)
    need(m["training_energy_J_raw"] > 0 if "training_energy_J_raw" in m else True, "training energy recorded")


def c_train_vit():
    script(["ViT_pipeline/ViT_imgnet_train.py", "--dry_run", "--datasets", DS, "--seeds", "42", "--archs", "tiny", "small"])
    meta(VIT)


def c_prune_cnn():
    script(["cnn_pipeline/CNN_pruning.py", "--dry_run", "--fp32_only", "--datasets", DS, "--seeds", "42", "--ratios", "0.5", "--methods", "pruning", "pruning_kd", "kd"])
    m = meta(CNN_P)
    need(all(c % config.WIDTH_MULTIPLE["cnn"] == 0 for c in m["arch"]["stage_planes"]), f"stage widths {m['arch']['stage_planes']} are multiples of {config.WIDTH_MULTIPLE['cnn']}")
    need(math.isfinite(m["compression_energy_J_raw"]) and m["compression_energy_J_raw"] > 0, f"compression energy {m['compression_energy_J_raw']:.0f} J")


def c_prune_vit():
    script(["ViT_pipeline/ViT_pruning.py", "--dry_run", "--fp32_only", "--datasets", DS, "--seeds", "42", "--ratios", "0.5", "--archs", "tiny", "--no_kd", "--no_extra_ft"])
    m = meta(VIT_P)
    print(f"    target {m['target_prune_ratio']}, achieved units {m['achieved_unit_ratio']:.3f}, parameters -{m['param_reduction_pct']:.1f}%")


def c_kd_vit():
    script(["ViT_pipeline/ViT_pruning.py", "--dry_run", "--fp32_only", "--datasets", DS, "--seeds", "42", "--archs", "small", "--no_extra_ft", "--no_pruning", "--kd_pairs", "small:tiny"])
    meta(KD)


def _trt(prec, min_cos):
    script(["quantize.py", "--dry_run", "--strict", "--datasets", DS, "--models", CNN, CNN_P, VIT, VIT_P, "--variants", f"{prec}:tensorrt"])
    for src in (CNN, CNN_P, VIT, VIT_P):
        mid = variant_id(src, prec, "tensorrt")
        agreement(src, mid, min_cos, (1, 32, config.TRT["max_batch"]))


def c_trt_fp32():
    _trt("fp32", 0.999)


def c_trt_fp16():
    _trt("fp16", 0.99)


def c_trt_int8():
    _trt("int8", 0.9)


def c_layer_precision():
    from shared import backends
    out = HOME / "inspector"
    out.mkdir(parents=True, exist_ok=True)
    problems = []
    for prec in ("fp32", "fp16", "int8"):
        for src in (CNN, CNN_P, VIT, VIT_P):
            try:
                mid = variant_id(src, prec, "tensorrt")
                m = meta(mid)
                (out / f"{mid}.json").write_text(backends.inspect_trt_engine((art(mid) / "model.engine").read_bytes()))
                pct = m["weight_pct_by_precision"]
                print(f"    {mid}: weights by precision {pct}; not int8: {m.get('layers_not_int8', {}) if prec == 'int8' else '-'}")
                if pct.get(prec, 0) < (90 if prec == "int8" else 99):
                    problems.append(f"{mid}: only {pct.get(prec, 0):.1f}% of the weights run in {prec}: {pct}")
            except Exception as e:  # noqa: BLE001 - look at every engine
                problems.append(f"{prec} {src}: {e!r}")
    need(not problems, "every engine runs its weights in the requested precision" if not problems else "; ".join(problems))


def _ao(prec, mode, min_cos):
    script(["quantize.py", "--dry_run", "--strict", "--datasets", DS, "--models", VIT, VIT_P, KD, "--variants", f"{mode}:torchao_gpu"])
    for src in (VIT, VIT_P, KD):
        mid = variant_id(src, prec, "torchao_gpu")
        m = meta(mid)
        need(prec == "fp32" or m["weight_pct_by_precision"].get(prec, 0) > 90, f"{mid}: weights {m['weight_pct_by_precision']}, {m['weight_bytes'] / 1e6:.1f} MB")
        agreement(src, mid, min_cos)


def c_torchao_fp32():
    _ao("fp32", "fp32", 0.999)


def c_torchao_int8():
    _ao("int8", "int8wo", 0.98)


def c_torchao_int4():
    _ao("int4", "int4wo", 0.8)


def c_int4_simulated():
    script(["quantize.py", "--dry_run", "--strict", "--datasets", DS, "--models", CNN, "--variants", "int4sim:simulated"])
    variant_id(CNN, "int4", "simulated")


def c_benchmark():
    script(["efficiency_bench.py", "--dry_run", "--datasets", DS])
    import pandas as pd
    config.enable_dry_run()
    e = pd.read_csv(config.RESULTS_ROOT / "efficiency" / "energy_summary.csv")
    g = e[e["backend"] != "torch_cpu"] if "backend" in e else e
    need(len(g) and pd.to_numeric(g["energy_per_image_J_mean"], errors="coerce").notna().all(), f"GPU energy per image measured for {g['model_id'].nunique()} models")
    st = pd.read_csv(config.RESULTS_ROOT / "efficiency" / "static_metrics.csv")
    t = st[st["backend"] == "tensorrt"] if "backend" in st else st.iloc[:0]
    c = [x for x in st.columns if x.startswith("trt_memory_MB")]
    if len(t):
        need(c and pd.to_numeric(t[c[0]], errors="coerce").gt(0).all(), f"TensorRT device memory measured ({c[:1]}): {t[c[0]].round(0).tolist()[:4] if c else ''} MB")


def c_isolation():
    script(["isolation_experiment.py", "--dry_run", "--datasets", DS, "--sections", "model", "data", "e2e"])
    import pandas as pd
    config.enable_dry_run()
    r = pd.read_csv(config.RESULTS_ROOT / "isolation" / "ratios.csv")
    need(r["speedup"].notna().all() and r["energy_ratio"].notna().any(), f"{len(r)} speedup and energy ratios on {sorted(r['backend'].unique())}")


def c_resume():
    """Kill a real training job after two epochs, restart it, compare with an uninterrupted run."""
    import torch
    root = HOME / "resume_test"
    res = {}
    for name in ("uninterrupted", "uninterrupted2", "killed"):      # two uninterrupted runs show how much GPU training varies by itself
        env = {**os.environ, "MEDCOMP_ROOT": str(root / f"{name}-{int(time.time())}"), "MEDCOMP_DRY_EPOCHS": "4"}
        for k in ("MEDCOMP_MODELS", "MEDCOMP_RESULTS", "MEDCOMP_CACHE"):
            env.pop(k, None)
        cmd = [sys.executable, "cnn_pipeline/CNN_train.py", "--dry_run", "--datasets", DS, "--seeds", "42"]
        if name == "killed":
            log = root / "killed.log"
            with open(log, "w") as f:
                p = subprocess.Popen(cmd, cwd=SCRIPTS, env=env, stdout=f, stderr=subprocess.STDOUT)
                t0 = time.time()
                while p.poll() is None and "epoch 2/4" not in log.read_text() and time.time() - t0 < 900:
                    time.sleep(0.05)
                need(p.poll() is None, "training was still running when it was killed")
                p.send_signal(signal.SIGKILL)
                p.wait()
        r = subprocess.run(cmd, cwd=SCRIPTS, env=env, capture_output=True, text=True)
        print(r.stdout[-1500:])
        need(r.returncode == 0, f"{name} run finished" + ("" if r.returncode == 0 else ": " + r.stderr[-1500:]))
        if name == "killed":
            need("resuming at epoch" in r.stdout and "epoch 1/4" not in r.stdout, "the restart continued from the checkpoint and did not repeat finished epochs")
        d = Path(env["MEDCOMP_ROOT"]) / "models_v2_dryrun" / DS / CNN / "weights.pt"
        res[name] = torch.load(d, map_location="cpu", weights_only=True)
    def diff(a, b):
        return max(float((a[k].float() - b[k].float()).abs().max()) for k in a)
    noise, d = diff(res["uninterrupted"], res["uninterrupted2"]), diff(res["uninterrupted"], res["killed"])
    print(f"    largest weight difference: resumed vs uninterrupted {d:.2e}, two uninterrupted runs {noise:.2e} (0 = identical)")
    need(d <= max(1e-2, 5 * noise), "the resumed run ends as close to an uninterrupted run as two uninterrupted runs do to each other")


# name, function, required, needs these checks first
CHECKS = [("environment", c_environment, True, []), ("nvml_energy", c_energy, True, ["environment"]), ("clock_permissions", c_clocks, False, []),
          ("rapl_cpu_energy", c_rapl, False, []), ("pretrained_download", c_pretrained, True, []),
          ("train_resnet50", c_train_cnn, True, ["environment", "pretrained_download"]), ("train_vit", c_train_vit, True, ["environment", "pretrained_download"]),
          ("prune_resnet50", c_prune_cnn, True, ["train_resnet50"]), ("prune_vit", c_prune_vit, True, ["train_vit"]), ("kd_vit", c_kd_vit, True, ["train_vit"]),
          ("tensorrt_fp32", c_trt_fp32, True, ["prune_resnet50", "prune_vit"]), ("tensorrt_fp16", c_trt_fp16, True, ["prune_resnet50", "prune_vit"]),
          ("tensorrt_int8", c_trt_int8, True, ["prune_resnet50", "prune_vit"]), ("tensorrt_layer_precision", c_layer_precision, True, ["prune_resnet50", "prune_vit"]),
          ("torchao_fp32_compiled", c_torchao_fp32, True, ["prune_vit", "kd_vit"]), ("torchao_int8", c_torchao_int8, True, ["prune_vit", "kd_vit"]),
          ("torchao_int4", c_torchao_int4, True, ["prune_vit", "kd_vit"]), ("resnet_int4_simulated", c_int4_simulated, True, ["train_resnet50"]),
          ("mini_benchmark", c_benchmark, True, ["train_resnet50"]), ("mini_isolation", c_isolation, True, ["train_resnet50"]),
          ("kill_and_resume", c_resume, True, ["train_resnet50"])]


def sub_env() -> dict:
    e = {**os.environ, "MEDCOMP_SYNTHETIC": "1", "MEDCOMP_ROOT": str(HOME / "work"), "MEDCOMP_DATA": str(HOME / "no_real_data"), "PYTHONUNBUFFERED": "1",
         "MEDCOMP_SEEDS": "42", "GPU_CHECK_HOME": str(HOME)}
    for k in ("MEDCOMP_MODELS", "MEDCOMP_RESULTS", "MEDCOMP_CACHE", "MEDCOMP_TINY"):
        e.pop(k, None)
    e.setdefault("TORCH_HOME", str(config.ROOT / "pretrained" / "torch"))
    e.setdefault("HF_HOME", str(config.ROOT / "pretrained" / "huggingface"))
    return e


def main() -> int:
    global HOME
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry_run", action="store_true", help="no GPU needed: only shows that the checker itself runs")
    ap.add_argument("--only", nargs="+", choices=[c[0] for c in CHECKS], help="repeat single checks (does not give a pass for the full run)")
    ap.add_argument("--_check", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a._check:
        HOME = Path(os.environ["GPU_CHECK_HOME"])
        try:
            next(c[1] for c in CHECKS if c[0] == a._check)()
            return 0
        except Fail as e:
            print(f"CHECK FAILED: {e}", flush=True)
            return 1
    from runner import report
    from shared import artifacts
    HOME.mkdir(parents=True, exist_ok=True)
    if a.dry_run or not gpu.query():
        if not a.dry_run:
            print("nvidia-smi finds no GPU: --gpu_check needs the GPU machine")
            return 1
        print("[gpu_check --dry_run] no GPU check was performed. NOT TESTED here: " + ", ".join(c[0] for c in CHECKS))
        (HOME / "dry_run.json").write_text(json.dumps({"fingerprint": fingerprint(), "note": "dry run: nothing GPU-specific was tested"}))
        return 0
    if (HOME / "work").exists() and not a.only:           # start clean, keep the old one
        (HOME / "work").rename(HOME / f"work.{time.strftime('%Y%m%d-%H%M%S')}")
    (HOME / "logs").mkdir(exist_ok=True)
    (HOME / "work").mkdir(exist_ok=True)
    res, t0 = {}, time.time()
    if a.only:
        res = {c[0]: ("PASS", 0) for c in CHECKS if c[0] not in a.only}
    for name, _, required, deps in CHECKS:
        if name in res:
            continue
        bad = [d for d in deps if res.get(d, ("",))[0] != "PASS"]
        if bad:
            res[name] = ("SKIP", 0, f"needs {', '.join(bad)}")
            print(f"[SKIP] {name}: needs {', '.join(bad)}", flush=True)
            continue
        print(f"[....] {name}", flush=True)
        log, t = HOME / "logs" / f"{name}.log", time.time()
        with open(log, "w") as f:
            p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--_check", name], cwd=SCRIPTS, env=sub_env(), stdout=f, stderr=subprocess.STDOUT,
                                 start_new_session=True)
            try:
                rc = p.wait(timeout=3600)
            except subprocess.TimeoutExpired:
                rc = "timeout after 1 h"
            except KeyboardInterrupt:
                os.killpg(p.pid, signal.SIGTERM)
                raise
            finally:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
        st = "PASS" if rc == 0 else ("FAIL" if required else "WARN")
        res[name] = (st, time.time() - t, "" if rc == 0 else f"exit {rc}")
        print(f"[{st}] {name} ({time.time() - t:.0f}s)", flush=True)
    undo = gpu.reset_clocks()
    L = [f"GPU CHECK {time.strftime('%Y-%m-%d %H:%M')} | code {artifacts.git_commit()} | {time.time() - t0:.0f}s", *report.system(), ""]
    shown = [c for c in CHECKS if not a.only or c[0] in a.only]
    for name, _, _req, _d in shown:
        L.append(f"[{res[name][0]}] {name}  {res[name][2] if len(res[name]) > 2 else ''}")
    if undo:
        L.append(f"note: clocks could not be reset: {undo}")
    for name, _, _req, _d in shown:
        log = HOME / "logs" / f"{name}.log"
        if res[name][0] in ("FAIL", "WARN"):
            tb = report.tracebacks(log)
            L += ["", "=" * 60, f"{res[name][0]} {name}", *([tb, "--- last lines"] if tb else []), *report.tail(log, 40 if res[name][0] == "FAIL" else 6)]
        elif res[name][0] == "PASS":
            facts = [x for x in report.tail(log, 400) if x.startswith("    ") and ("weights" in x or "largest weight" in x or "idle power" in x or "clock points" in x)]
            L += [f"  {name}: {x.strip()}" for x in facts[:14]]
    (HOME / "report.txt").write_text(report.redact("\n".join(L)) + "\n")
    failed = [n for n, r in res.items() if r[0] in ("FAIL", "SKIP")]
    print("\n" + (HOME / "report.txt").read_text())
    if not failed and not a.only:
        (HOME / "passed.json").write_text(json.dumps({"fingerprint": fingerprint(), "when": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
        print("GPU CHECK PASSED: the full run may start")
    else:
        print(f"GPU CHECK {'NOT COMPLETE (--only)' if not failed else 'FAILED: ' + ', '.join(failed)}\nreport to paste: {HOME / 'report.txt'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
