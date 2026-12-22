#!/usr/bin/env python3
"""Isolate the effect of compression from everything around it (data loading, fixed overheads, clocks).

 1 MODEL ONLY   inputs already on the GPU; batch sizes config.ISOLATION['batch_sizes'] (out-of-memory sizes skipped)
 2 DATA ONLY    the same input pipelines feeding a no-op model: PIL DataLoader with several worker counts, and
                the cached uint8 pipeline
 3 END TO END   both pipelines with the real model: each baseline, its most pruned fp32 model and its
                smallest compressed model
 4 FIT          batch_time = a + b * batch_size: a = fixed overhead per batch, b = cost per image, with 95% CIs. A
                poor fit is reported as poor and its a and b are left out of the conclusions
 5 CLOCK TEST   a few small and large models with core and memory clocks varied separately (needs passwordless sudo
                nvidia-smi); clocks are always restored

Design: models are compared only with the fp32 baseline on the SAME backend. Every compressed model is measured
right next to its baseline at the same batch size, in random order. At least 3 repeats, each in a fresh process.
Warm-up before each window, GPU synchronized, idle power subtracted, temperature / clocks / throttling logged.
Refuses to run if another process uses the GPU. Every window is saved at once; a restart measures only what
is missing.

Outputs: results_v2/isolation/
    measurements/{model,data,e2e,clock,errors}.jsonl     raw rows
    ratios.csv      speedup and energy ratio vs the baseline, 95% CI over repeats
    effects.csv     pruning/KD alone, precision alone, combined, and their interaction
    fits.csv  data_only.csv  end_to_end.csv  clock_test.csv  saturation.csv  report.md

    python isolation_experiment.py [--datasets ...] [--sections model data e2e clock] [--analyze_only] [--dry_run]
"""
from __future__ import annotations

import argparse
import atexit
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import efficiency_bench as eb  # noqa: E402
from shared import artifacts, backends, config, data, energy, results, signature  # noqa: E402

CFG = dict(config.ISOLATION)
SECTIONS = ["model", "data", "e2e", "clock"]
CUDA = torch.cuda.is_available()


def out_dir() -> Path:
    d = config.RESULTS_ROOT / "isolation"
    (d / "measurements").mkdir(parents=True, exist_ok=True)
    return d


def write_row(kind: str, row: dict):
    with open(out_dir() / "measurements" / f"{kind}.jsonl", "a") as f:
        f.write(json.dumps({k: eb._clean(v) for k, v in row.items()}, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_kind(kind: str) -> pd.DataFrame:
    p, rows = out_dir() / "measurements" / f"{kind}.jsonl", []
    for line in p.read_text().splitlines() if p.exists() else []:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    df = pd.DataFrame(rows)
    return df.drop_duplicates("unit", keep="last").reset_index(drop=True) if "unit" in df else df


def done(kind: str) -> set:
    df = read_kind(kind)
    return set(df["unit"]) if "unit" in df else set()


def apply_dry_run():
    config.enable_dry_run()
    CFG.update(batch_sizes=[1, 4, 8], repeats=2, window_min_s=0.2, window_step_s=0.1, window_max_s=0.4, slice_s=0.1,
               warmup_cap_s=0.2, pil_workers=[0, 2], pipeline_batch_size=8, pipeline_window_s=0.4, clock_batch_size=8,
               clock_settle_s=0.1)
    eb.CFG.update(warmup_window_s=0.05, warmup_cap_s=0.2)


# ---------------------------------------------------------------------------
# What is compared with what
# ---------------------------------------------------------------------------
def groups(datasets) -> list:
    """One group per (dataset, backend, fp32 baseline). Compressed models with identical shapes (e.g. CNN pruning
    and KD at one ratio) are measured once; 'same_shape_as' lists the others."""
    out = []
    be_ok = [b for b in config.ISOLATION["precisions"] if (b == "torch_cpu") != CUDA]
    for ds in datasets:
        # all metas are needed to find a baseline: 'baseline_model' names the torch_eager one
        metas = {m["model_id"]: m for m in artifacts.list_metas(ds) if m["seed"] == config.TRAIN_SEEDS[0]}
        by_base, orphans = {}, []
        for mid, m in metas.items():
            if m["backend"] not in be_ok or m["precision"] not in config.ISOLATION["precisions"][m["backend"]]:
                continue
            ref = results.reference_id(m, metas)      # a KD student's reference is its teacher's baseline
            if ref:
                by_base.setdefault(ref, []).append(m)
            else:
                orphans.append(mid)
        if orphans:
            print(f"[isolation] WARNING: {ds}: no fp32 baseline on the same backend for {orphans}; not compared", flush=True)
        for ref, ms in sorted(by_base.items()):
            seen, items = {signature.signature(metas[ref]): None}, []
            for m in sorted(ms, key=lambda m: (results.method_of(m) != "pruning", m["model_id"])):
                s = signature.signature(m)
                if s in seen:
                    if seen[s] is not None:
                        seen[s]["same_shape_as"].append(m["model_id"])
                    continue
                seen[s] = {"meta": m, "sig": s, "same_shape_as": []}
                items.append(seen[s])
            out.append({"dataset": ds, "backend": metas[ref]["backend"], "baseline": metas[ref], "items": items,
                        "key": f"{ds}|{ref}"})
    return out


def ident(m: dict) -> dict:
    return {"dataset": m["dataset"], "model_id": m["model_id"], "source_arch": m["source_arch"], "backend": m["backend"],
            "precision": m["precision"], "method": results.method_of(m), "base_chain": artifacts.base_chain(m["method_chain"]),
            "ratio": m.get("target_prune_ratio"), "achieved_unit_ratio": m.get("achieved_unit_ratio"), "params": m["params"],
            "weight_bytes": m.get("weight_bytes")}


def e2e_models(g: dict) -> list:
    """Baseline, the most pruned fp32 model, and the smallest compressed model by weight bytes."""
    metas = [i["meta"] for i in g["items"]]
    pick = {g["baseline"]["model_id"]: g["baseline"]}
    pruned = [m for m in metas if m["precision"] == "fp32"]
    if pruned:
        m = min(pruned, key=lambda m: m["params"])
        pick[m["model_id"]] = m
    if metas:
        m = min(metas, key=lambda m: m.get("weight_bytes") or math.inf)
        pick[m["model_id"]] = m
    return list(pick.values())


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------
TELEM = [f"telem_{c}_{a}" for c in ("sm_clock_MHz", "mem_clock_MHz", "temp_C", "gpu_util_pct", "mem_bw_util_pct", "power_W")
         for a in ("mean", "min", "max")] + ["throttled", "throttled_frac", "throttle_reasons_or"]


def measure_model(lm, bs: int) -> dict:
    x = eb.make_input(lm, bs)
    w = eb.warmup(lm, x, lm.device)
    r = energy.sliced_energy(lambda: lm(x), bs, domain="gpu" if CUDA else "cpu", min_s=CFG["window_min_s"],
                             step_s=CFG["window_step_s"], max_s=CFG["window_max_s"], slice_s=CFG["slice_s"],
                             ci_rel=CFG["ci_rel"], name=f"iso:{lm.model_id}:{bs}")
    keep = ["window_s", "images", "throughput_img_s", "energy_per_image_J", "energy_per_image_J_raw", "energy_J_raw",
            "idle_W_used", "energy_ci_halfwidth_rel", "energy_stop_reason"] + TELEM
    return {**{k: r.get(k) for k in keep}, "batch_ms": 1e3 * bs / r["throughput_img_s"], **w}


def worker_model(g: dict, rep: int):
    todo_done = done("model")
    rng = np.random.default_rng([config.EVAL_SEED, rep, abs(hash_int(g["key"]))])
    pairs = [(i, bs) for i in range(len(g["items"])) for bs in CFG["batch_sizes"]]
    if not g["items"]:
        return
    unit = lambda sig, role, bs: f"{g['key']}|{sig}|{role}|{bs}|{rep}"  # noqa: E731
    need = [p for p in pairs if unit(g["items"][p[0]]["sig"], "model", p[1]) not in todo_done
            or unit(g["items"][p[0]]["sig"], "baseline", p[1]) not in todo_done]
    if not need:
        return
    base = backends.load(g["baseline"]["_dir"])
    order = [int(i) for i in rng.permutation(sorted({i for i, _ in need}))]
    for n, i in enumerate(order):
        it = g["items"][i]
        try:
            lm = backends.load(it["meta"]["_dir"])
        except Exception as e:  # noqa: BLE001
            fail("model", it["meta"], e)
            continue
        oom_at = math.inf
        sizes = [bs for j, bs in need if j == i]
        for bs in [int(b) for b in rng.permutation(sizes)]:
            roles = [("baseline", base, g["baseline"]), ("model", lm, it["meta"])]
            if rng.random() < 0.5:
                roles.reverse()
            rows = []
            for pos, (role, model, meta) in enumerate(roles):
                row = {**ident(meta), "unit": unit(it["sig"], role, bs), "group": g["key"], "pair_sig": it["sig"], "role": role,
                       "compared_model": it["meta"]["model_id"], "same_shape_as": ",".join(it["same_shape_as"]),
                       "batch_size": bs, "rep": rep, "position": pos, "pid": os.getpid()}
                if bs >= oom_at or (model.backend_name == "tensorrt" and bs > config.TRT["max_batch"]):
                    rows.append({**row, "skipped": "OOM" if bs >= oom_at else "above TensorRT max_batch"})
                    continue
                try:
                    rows.append({**row, **measure_model(model, bs)})
                except Exception as e:  # noqa: BLE001
                    if not eb.is_oom(e):
                        fail("model", meta, e)
                        rows = []
                        break
                    oom_at = bs
                    rows.append({**row, "skipped": "OOM"})
                    torch.cuda.empty_cache()
            for r in rows:                     # a pair is saved together, so it is always measured side by side
                write_row("model", r)
        print(f"[progress] model-only rep {rep} {g['key']}: {n + 1}/{len(order)} {it['meta']['model_id']}", flush=True)
        del lm
        if CUDA:
            torch.cuda.empty_cache()


def hash_int(s: str) -> int:
    import zlib
    return zlib.crc32(s.encode())


def fail(kind: str, meta: dict, e: Exception):
    import traceback
    print(f"  FAILED {kind} {meta.get('model_id')}:\n{traceback.format_exc()}", flush=True)
    write_row("errors", {"kind": kind, "model_id": meta.get("model_id"), "run_id": os.environ.get("MEDCOMP_BENCH_RUN", ""),
                         "error": repr(e)[:500]})
    if CUDA:
        torch.cuda.empty_cache()


class NoOp:
    """The 'model' of the DATA ONLY measurement: the batch arrives on the GPU, normalized, and nothing else."""

    model_id = "no-op"

    def __init__(self):
        self.device = torch.device("cuda" if CUDA else "cpu")
        self.input_dtype = torch.float32

    def __call__(self, x):
        return x


def pipelines() -> list:
    ws = sorted({min(w, os.cpu_count() or 1) for w in CFG["pil_workers"]})
    return [("cached_u8", 0)] + [("pil", w) for w in ws]


def batches(kind: str, workers: int, bs: int, device, dtype):
    """Endless stream of normalized batches on `device` from one of the two real input pipelines."""
    ds = CFG["pipeline_dataset"]
    if kind == "cached_u8":
        x_u8, labels = data.cached_split(ds, "test")
        while True:
            for x, _ in data.iter_cached(ds, "test", bs, device, dtype, x_u8=x_u8, labels=labels):
                if len(x) == bs:
                    yield x
    loader = data.make_loader(ds, "train", bs, augment="none", shuffle=False, num_workers=workers, drop_last=True)
    while True:
        for x, _ in loader:
            yield x.to(device, dtype, non_blocking=True)


def measure_pipeline(kind: str, workers: int, lm) -> dict:
    bs = CFG["pipeline_batch_size"]
    it = batches(kind, workers, bs, lm.device, lm.input_dtype)
    for _ in range(max(3, workers + 1)):          # start the workers, fill the prefetch queue, warm the model
        lm(next(it))
    eb.sync(lm.device)
    n, t0 = 0, time.perf_counter()
    with energy.EnergyWindow(f"iso:{kind}{workers}:{lm.model_id}", codecarbon=False) as w:
        while time.perf_counter() - t0 < CFG["pipeline_window_s"]:
            lm(next(it))
            n += bs
            if n % (8 * bs) == 0:
                eb.sync(lm.device)                  # bounded queue: the loop must not run ahead of the GPU
        eb.sync(lm.device)
        dt = time.perf_counter() - t0
    del it
    r = w.result
    return {"pipeline": kind, "workers": workers, "batch_size": bs, "images": n, "window_s": dt, "throughput_img_s": n / dt,
            "energy_per_image_J": r.get("energy_J", math.nan) / n, "energy_per_image_J_raw": r.get("energy_J_raw", math.nan) / n,
            **{k: r.get(k) for k in TELEM}}


def worker_data(rep: int):
    have = done("data")
    ps = pipelines()
    for i in np.random.default_rng([config.EVAL_SEED, rep, 1]).permutation(len(ps)):
        kind, w = ps[int(i)]
        u = f"{kind}|{w}|{CFG['pipeline_batch_size']}|{rep}"
        if u in have:
            continue
        write_row("data", {"unit": u, "rep": rep, **measure_pipeline(kind, w, NoOp())})
        print(f"[progress] data-only rep {rep}: {kind} workers={w}", flush=True)


def best_pil_workers() -> int:
    d = read_kind("data")
    if not d.empty:                    # repeat 0 decides, so every repeat uses the same number of workers
        d = d[(d["pipeline"] == "pil") & (d["rep"] == 0)]
    return int(d.groupby("workers")["throughput_img_s"].mean().idxmax()) if not d.empty else 4


def worker_e2e(gs: list, rep: int):
    have = done("e2e")
    tasks = [(m, k, w) for g in gs for m in e2e_models(g) for k, w in (("cached_u8", 0), ("pil", best_pil_workers()))]
    for n, i in enumerate(np.random.default_rng([config.EVAL_SEED, rep, 2]).permutation(len(tasks))):
        m, kind, w = tasks[int(i)]
        u = f"{m['dataset']}|{m['model_id']}|{kind}|{w}|{CFG['pipeline_batch_size']}|{rep}"
        if u in have:
            continue
        try:
            lm = backends.load(m["_dir"])
            # model-only throughput at the same batch size, right before, in the same process
            mo = measure_model(lm, CFG["pipeline_batch_size"])
            write_row("e2e", {"unit": u, "rep": rep, **ident(m), **measure_pipeline(kind, w, lm),
                              "model_only_img_s": mo["throughput_img_s"]})
            del lm
        except Exception as e:  # noqa: BLE001
            fail("e2e", m, e)
        if CUDA:
            torch.cuda.empty_cache()
        print(f"[progress] end-to-end rep {rep}: {n + 1}/{len(tasks)} {m['model_id']} {kind}", flush=True)


# ---------------------------------------------------------------------------
# Clock test
# ---------------------------------------------------------------------------
def smi(args: list) -> subprocess.CompletedProcess:
    return subprocess.run(["sudo", "-n", "nvidia-smi", "-i", "0"] + args, capture_output=True, text=True, timeout=30)


def restore_clocks() -> list:
    """Undo -lgc and -lmc. Returns error texts (empty = both restored)."""
    errs = []
    for a in ("-rgc", "-rmc"):
        try:
            r = smi([a])
            if r.returncode != 0 or "not supported" in (r.stdout + r.stderr).lower():
                errs.append(f"{a}: {(r.stdout + r.stderr).strip()[:200]}")
        except Exception as e:  # noqa: BLE001
            errs.append(f"{a}: {e}")
    return errs


def supported_clocks() -> dict:
    """{memory MHz: [core MHz, ...]} from nvidia-smi."""
    r = subprocess.run(["nvidia-smi", "-i", "0", "--query-supported-clocks=mem,gr", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=30)
    out = {}
    for line in r.stdout.splitlines():
        try:
            m, g = (int(x) for x in line.split(","))
        except ValueError:
            continue
        out.setdefault(m, []).append(g)
    return out


def clock_points(sup: dict, fracs) -> list:
    """(label, core MHz, memory MHz): core sweep at the highest memory clock, memory sweep at a core clock both
    memory clocks support."""
    if not sup:
        return []
    mem = sorted(sup, reverse=True)
    near = lambda xs, v: min(xs, key=lambda x: abs(x - v))  # noqa: E731
    top = max(sup[mem[0]])
    pts = [("core", near(sup[mem[0]], f * top), mem[0]) for f in fracs]
    if len(mem) > 1:
        common = max(set(sup[mem[0]]) & set(sup[mem[1]]) or {0})
        if common:
            pts += [("memory", common, mem[0]), ("memory", common, mem[1])]
    return list(dict.fromkeys(pts))


def set_clocks(core: int, mem: int) -> str:
    """'' if both were accepted, else the reason."""
    for a in (["-lgc", f"{core},{core}"], ["-lmc", f"{mem},{mem}"]):
        r = smi(a)
        txt = (r.stdout + r.stderr).strip()
        if r.returncode != 0 or "not supported" in txt.lower() or "permission" in txt.lower():
            return f"nvidia-smi {' '.join(a)} refused: {txt[:200]}"
    return ""


def clock_models(gs: list) -> list:
    """Smallest and largest fp32 model of each family on TensorRT (eager if there is no TensorRT)."""
    be = "tensorrt" if any(g["backend"] == "tensorrt" for g in gs) else "torch_eager"
    ms = {}
    for g in gs:
        if g["backend"] == be:
            for m in [g["baseline"]] + [i["meta"] for i in g["items"]]:
                if m["precision"] == "fp32":
                    ms[m["model_id"]] = m
    pick = []
    for fam in ("cnn", "vit"):
        f = sorted((m for m in ms.values() if results.family(m) == fam), key=lambda m: m["params"])
        pick += [f[0], f[-1]] if len(f) > 1 else f
    return pick


def worker_clock(gs: list):
    d = out_dir()
    status = {"status": "ok"}
    if not CUDA:
        status = {"status": "skipped", "reason": "no CUDA GPU"}
    else:
        pts = clock_points(supported_clocks(), CFG["clock_core_fracs"])
        why = "nvidia-smi lists no supported clocks" if not pts else set_clocks(pts[0][1], pts[0][2])
        if why:
            restore_clocks()
            status = {"status": "skipped", "reason": why}
    if status["status"] == "skipped":
        print(f"[clock test] SKIPPED: {status['reason']}. Everything else is unaffected.", flush=True)
        artifacts.atomic_text(d / "clock_status.json", json.dumps(status, indent=2))
        return
    atexit.register(restore_clocks)
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, lambda *_: sys.exit(143))        # run the finally/atexit restore on a normal stop
    have = done("clock")
    try:
        for m in clock_models(gs):
            todo = [(r, p) for r in range(CFG["repeats"]) for p in pts if f"{m['dataset']}|{m['model_id']}|{p}|{r}" not in have]
            if not todo:
                continue
            lm = backends.load(m["_dir"])
            for i in np.random.default_rng([config.EVAL_SEED, hash_int(m["model_id"])]).permutation(len(todo)):
                r, p = todo[int(i)]
                why = set_clocks(p[1], p[2])
                if why:
                    status = {"status": "partial", "reason": why}
                    continue
                time.sleep(CFG["clock_settle_s"])
                write_row("clock", {"unit": f"{m['dataset']}|{m['model_id']}|{p}|{r}", "rep": r, **ident(m), "sweep": p[0],
                                    "core_MHz_set": p[1], "mem_MHz_set": p[2], "batch_size": CFG["clock_batch_size"],
                                    **measure_model(lm, CFG["clock_batch_size"])})
            del lm
            torch.cuda.empty_cache()
            print(f"[progress] clock test: {m['model_id']}", flush=True)
    finally:
        errs = restore_clocks()
        status["restored"] = not errs
        if errs:
            status["restore_errors"] = errs
            print(f"[clock test] WARNING: clocks may not be restored: {errs}. Run: sudo nvidia-smi -rgc; sudo nvidia-smi -rmc", flush=True)
        artifacts.atomic_text(d / "clock_status.json", json.dumps(status, indent=2))


# ---------------------------------------------------------------------------
# Analysis (pure functions of the saved rows)
# ---------------------------------------------------------------------------
def t_ci(v) -> tuple:
    """(mean, low, high) with a Student-t 95% interval over repeats."""
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return math.nan, math.nan, math.nan
    if len(v) == 1:
        return float(v[0]), math.nan, math.nan
    h = energy._t975(len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))
    return float(v.mean()), float(v.mean() - h), float(v.mean() + h)


def ratio_ci(logs) -> dict:
    m, lo, hi = t_ci(logs)
    return {"": math.exp(m) if np.isfinite(m) else math.nan, "_ci_low": math.exp(lo) if np.isfinite(lo) else math.nan,
            "_ci_high": math.exp(hi) if np.isfinite(hi) else math.nan}


def paired_logs(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (group, compared model, bs, repeat): log speedup and log energy ratio vs the baseline
    measured next to it."""
    if df.empty:
        return df
    if "skipped" in df:
        df = df[df["skipped"].isna()]
    k = ["group", "pair_sig", "batch_size", "rep"]
    a, b = df[df["role"] == "model"], df[df["role"] == "baseline"]
    m = a.merge(b[k + ["throughput_img_s", "energy_per_image_J", "model_id"]], on=k, suffixes=("", "_ref"))
    m["log_speedup"] = np.log(m["throughput_img_s"].astype(float) / m["throughput_img_s_ref"].astype(float))
    e, er = pd.to_numeric(m["energy_per_image_J"], errors="coerce"), pd.to_numeric(m["energy_per_image_J_ref"], errors="coerce")
    m["log_energy_ratio"] = np.log((e / er).where((e > 0) & (er > 0)))
    return m


ID = ["dataset", "backend", "source_arch", "model_id", "base_chain", "method", "ratio", "achieved_unit_ratio", "precision"]


def ratios_table(p: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (g, sig, bs), x in p.groupby(["group", "pair_sig", "batch_size"]) if not p.empty else []:
        r = {**{c: x[c].iloc[0] for c in ID}, "baseline": x["model_id_ref"].iloc[0], "same_shape_as": x["same_shape_as"].iloc[0],
             "batch_size": bs, "n_reps": x["rep"].nunique(), "throughput_img_s": x["throughput_img_s"].mean(),
             "baseline_throughput_img_s": x["throughput_img_s_ref"].mean()}
        r.update({f"speedup{k}": v for k, v in ratio_ci(x["log_speedup"]).items()})
        r.update({f"energy_ratio{k}": v for k, v in ratio_ci(x["log_energy_ratio"]).items()})
        r["throttled"] = bool(x["throttled"].fillna(False).astype(bool).any()) if "throttled" in x else None
        rows.append(r)
    return pd.DataFrame(rows)


def effects_table(p: pd.DataFrame) -> pd.DataFrame:
    """Log ratios vs the fp32 baseline of the same backend, per repeat:
        size effect       compressed fp32 / baseline fp32          (pruning or KD alone)
        precision effect  baseline at low precision / baseline fp32
        combined          compressed at low precision / baseline fp32
        interaction       combined / (size x precision): 1 = the effects simply multiply"""
    rows = []
    if p.empty:
        return pd.DataFrame()
    for (g, bs), x in p.groupby(["group", "batch_size"]):
        def series(chain, prec, col):
            s = x[(x["base_chain"] == chain) & (x["precision"] == prec)]
            return s.groupby("rep")[col].mean()
        chains = [c for c in x["base_chain"].unique() if c not in ("baseline", "baseline_ft")]
        for c in chains:
            for prec in [q for q in x["precision"].unique() if q != "fp32"]:
                r = {**{k: x[k].iloc[0] for k in ("dataset", "backend", "source_arch")}, "base_chain": c, "precision": prec, "batch_size": bs}
                for col, nm in (("log_speedup", "speedup"), ("log_energy_ratio", "energy_ratio")):
                    s, q, b = series(c, "fp32", col), series("baseline", prec, col), series(c, prec, col)
                    for lab, v in (("size", s), ("precision", q), ("combined", b), ("interaction", (b - s - q).dropna())):
                        r.update({f"{nm}_{lab}{k}": z for k, z in ratio_ci(v.values).items()})
                rows.append(r)
    return pd.DataFrame(rows)


def fit_line(bs, ms) -> dict:
    """Weighted least squares of batch_ms = a + b*bs (weights 1/ms^2: equal relative error). 95% CIs."""
    x, y = np.asarray(bs, float), np.asarray(ms, float)
    ok = np.isfinite(x) & np.isfinite(y) & (y > 0)
    x, y = x[ok], y[ok]
    if len(np.unique(x)) < 3 or len(x) < 4:
        return {"fit_ok": False, "fit_note": "fewer than 3 batch sizes"}
    W = 1 / y
    A = np.stack([np.ones_like(x), x], 1)
    coef, *_ = np.linalg.lstsq(A * W[:, None], y * W, rcond=None)
    res = (y - A @ coef) * W                         # relative residuals
    dof = len(x) - 2
    cov = np.linalg.inv((A * W[:, None]).T @ (A * W[:, None])) * float(res @ res) / dof
    h = energy._t975(dof) * np.sqrt(np.diag(cov))
    med = pd.Series(np.abs(res)).groupby(x).median()
    ybar = np.average(y, weights=W ** 2)
    r2 = 1 - float(res @ res) / float((((y - ybar) * W) ** 2).sum())
    out = {"a_ms": coef[0], "a_ci_low": coef[0] - h[0], "a_ci_high": coef[0] + h[0], "b_ms_per_image": coef[1],
           "b_ci_low": coef[1] - h[1], "b_ci_high": coef[1] + h[1], "r2": r2, "max_rel_residual": float(med.max()), "n": len(x)}
    why = []
    if r2 < CFG["fit_min_r2"]:
        why.append(f"R2 {r2:.3f} < {CFG['fit_min_r2']}")
    if med.max() > CFG["fit_max_rel_resid"]:
        why.append(f"off by {med.max():.0%} at batch size {int(med.idxmax())}")
    if coef[1] - h[1] <= 0:
        why.append("per-image cost not distinguishable from 0")
    return {**out, "fit_ok": not why, "fit_note": "; ".join(why) or "good"}


def fits_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    if "skipped" in df:
        df = df[df["skipped"].isna()]
    df = df.assign(ratio=df["ratio"].astype(float), achieved_unit_ratio=df["achieved_unit_ratio"].astype(float))
    return pd.DataFrame([{**dict(zip(ID, key)), **fit_line(g["batch_size"], g["batch_ms"])}
                         for key, g in df.groupby(ID, dropna=False)])


def saturation_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if df.empty:
        return df
    if "skipped" in df:
        df = df[df["skipped"].isna()]
    for (ds, be, mid), g in df.groupby(["dataset", "backend", "model_id"]):
        t = g.groupby("batch_size")["throughput_img_s"].mean().sort_index()
        if len(t) < 2:
            continue
        gain = t.iloc[-1] / t.iloc[-2] - 1
        rows.append({"dataset": ds, "backend": be, "model_id": mid, "largest_batch_size": int(t.index[-1]), "previous_batch_size": int(t.index[-2]),
                     "gain_at_largest": gain, "not_saturated": bool(gain > CFG["not_saturated_gain"]),
                     "best_throughput_img_s": t.max()})
    return pd.DataFrame(rows)


def classify(model_img_s: float, data_img_s: float, e2e_img_s: float) -> str:
    """model-limited: the data pipeline alone is clearly faster than the model and the end-to-end rate
    reaches the model's rate. data-limited: the reverse. Otherwise mixed."""
    if not all(np.isfinite([model_img_s, data_img_s, e2e_img_s])):
        return "not measured"
    if data_img_s >= CFG["limit_ratio"] * model_img_s and e2e_img_s >= CFG["limit_reach"] * model_img_s:
        return "model-limited"
    if model_img_s >= CFG["limit_ratio"] * data_img_s and e2e_img_s >= CFG["limit_reach"] * data_img_s:
        return "data-limited"
    return "mixed"


def e2e_table(e: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    if e.empty:
        return e
    dm = d.groupby(["pipeline", "workers"])["throughput_img_s"].mean() if not d.empty else {}
    rows = []
    for (ds, be, mid, pl, w), g in e.groupby(["dataset", "backend", "model_id", "pipeline", "workers"]):
        t, lo, hi = t_ci(g["throughput_img_s"])
        mo, da = float(g["model_only_img_s"].mean()), float(dm.get((pl, w), math.nan))
        rows.append({**{c: g[c].iloc[0] for c in ID}, "pipeline": pl, "workers": w, "batch_size": int(g["batch_size"].iloc[0]),
                     "n_reps": g["rep"].nunique(), "end_to_end_img_s": t, "end_to_end_ci_low": lo, "end_to_end_ci_high": hi,
                     "model_only_img_s": mo, "data_only_img_s": da, "limited_by": classify(mo, da, t),
                     "energy_per_image_J": pd.to_numeric(g["energy_per_image_J"], errors="coerce").mean()})
    out = pd.DataFrame(rows)
    base = out[(out["base_chain"] == "baseline") & (out["precision"] == "fp32")].set_index(["dataset", "backend", "source_arch", "pipeline"])["end_to_end_img_s"]
    ref = [base.get((r.dataset, r.backend, r.source_arch, r.pipeline), math.nan) for r in out.itertuples()]
    out["end_to_end_speedup"] = out["end_to_end_img_s"] / ref
    mb = out[(out["base_chain"] == "baseline") & (out["precision"] == "fp32")].set_index(["dataset", "backend", "source_arch", "pipeline"])["model_only_img_s"]
    out["model_only_speedup"] = out["model_only_img_s"] / [mb.get((r.dataset, r.backend, r.source_arch, r.pipeline), math.nan) for r in out.itertuples()]
    return out


def clock_table(c: pd.DataFrame) -> pd.DataFrame:
    """Elasticity d log(throughput) / d log(clock) with the other clock fixed: 1 = proportional, 0 = no effect.
    Uses the clocks telemetry actually saw, not the requested ones."""
    rows = []
    for mid, g in c.groupby("model_id") if not c.empty else []:
        r = {k: g[k].iloc[0] for k in ("dataset", "model_id", "source_arch", "backend", "precision", "params", "batch_size")}
        for sweep, col, setc in (("core", "telem_sm_clock_MHz_mean", "core_MHz_set"), ("memory", "telem_mem_clock_MHz_mean", "mem_MHz_set")):
            s = g[g["sweep"] == sweep]
            x = pd.to_numeric(s[col], errors="coerce") if col in s else pd.Series(dtype=float)
            r[f"{sweep}_clocks_tested_MHz"] = sorted(int(v) for v in s[setc].unique()) if len(s) else []
            r[f"{sweep}_elasticity"] = math.nan
            if len(s) >= 2 and x.notna().all() and x.max() / x.min() > 1.05:
                r[f"{sweep}_elasticity"] = float(np.polyfit(np.log(x), np.log(s["throughput_img_s"].astype(float)), 1)[0])
        ec, em = r["core_elasticity"], r["memory_elasticity"]
        if np.isfinite(ec) and np.isfinite(em):
            r["throughput_follows"] = "core clock" if ec - em > 0.2 else "memory clock" if em - ec > 0.2 else "both"
        else:
            r["throughput_follows"] = "undetermined: " + ("the memory clock could not be varied" if np.isfinite(ec) else "clocks did not move")
        rows.append(r)
    return pd.DataFrame(rows)


def md(df: pd.DataFrame, cols: list, n: int = 60) -> str:
    if df.empty:
        return "_not measured_\n"
    d = df[[c for c in cols if c in df]].head(n)
    try:
        return d.to_markdown(index=False, floatfmt=".3g") + ("\n" if len(df) <= n else f"\n\n({len(df)} rows; full table in the CSV)\n")
    except ImportError:
        return "```\n" + d.to_string(index=False) + "\n```\n"


def analyze():
    d = out_dir()
    raw = {k: read_kind(k) for k in SECTIONS}
    p = paired_logs(raw["model"])
    T = {"ratios": ratios_table(p), "effects": effects_table(p), "fits": fits_table(raw["model"]), "saturation": saturation_table(raw["model"]),
         "end_to_end": e2e_table(raw["e2e"], raw["data"]), "clock_test": clock_table(raw["clock"])}
    if not raw["data"].empty:
        T["data_only"] = pd.DataFrame([{"pipeline": k[0], "workers": k[1], "batch_size": k[2], "n_reps": len(g),
                                        **dict(zip(("throughput_img_s", "ci_low", "ci_high"), t_ci(g["throughput_img_s"])))}
                                       for k, g in raw["data"].groupby(["pipeline", "workers", "batch_size"])])
    else:
        T["data_only"] = pd.DataFrame()
    for k, v in T.items():
        artifacts.atomic_csv(v, d / f"{k}.csv")
    st = json.loads((d / "clock_status.json").read_text()) if (d / "clock_status.json").exists() else {"status": "not run"}
    big = T["ratios"][T["ratios"]["batch_size"] == T["ratios"]["batch_size"].max()] if not T["ratios"].empty else T["ratios"]
    eb_ = T["effects"][T["effects"]["batch_size"] == T["effects"]["batch_size"].max()] if not T["effects"].empty else T["effects"]
    f, s = T["fits"], T["saturation"]
    poor = f[~f["fit_ok"].astype(bool)] if not f.empty else f
    ns = s[s["not_saturated"]] if not s.empty else s
    L = ["# Isolation experiment", "",
         "Each ratio compares a compressed model with the fp32 baseline on the SAME backend, measured side by side. "
         "Speedup > 1 is faster; energy ratio < 1 uses less energy per image (idle power subtracted). 95% CIs over repeats.", "",
         "## Speedup and energy at the largest batch size", "",
         md(big, ["backend", "source_arch", "base_chain", "precision", "batch_size", "speedup", "speedup_ci_low", "speedup_ci_high",
                  "energy_ratio", "energy_ratio_ci_low", "energy_ratio_ci_high", "n_reps"]), "",
         "## Pruning/KD and precision, separately and together", "",
         "`interaction` = combined / (size x precision); 1 means the two effects simply multiply.", "",
         md(eb_, ["backend", "source_arch", "base_chain", "precision", "speedup_size", "speedup_precision", "speedup_combined",
                  "speedup_interaction", "energy_ratio_size", "energy_ratio_precision", "energy_ratio_combined"]), "",
         "## Fixed overhead (a) and per-image cost (b): batch_ms = a + b * batch size", "",
         md(f[f["fit_ok"].astype(bool)] if not f.empty else f, ["backend", "model_id", "a_ms", "a_ci_low", "a_ci_high", "b_ms_per_image", "b_ci_low", "b_ci_high", "r2"]), "",
         f"**{len(poor)} of {len(f)} fits are poor and must not be used:** " + ("; ".join(f"{r.model_id} ({r.fit_note})" for r in poor.head(20).itertuples()) or "none"), "",
         "## Not saturated", "",
         f"Still gaining > {CFG['not_saturated_gain']:.0%} throughput at the largest batch size (their peak throughput is underestimated): "
         + (", ".join(f"{r.model_id} (+{r.gain_at_largest:.0%})" for r in ns.itertuples()) or "none"), "",
         "## Input pipelines alone (no-op model)", "", md(T["data_only"], ["pipeline", "workers", "batch_size", "throughput_img_s", "ci_low", "ci_high"]), "",
         "## End to end", "", md(T["end_to_end"], ["backend", "source_arch", "base_chain", "precision", "pipeline", "workers", "model_only_img_s", "data_only_img_s",
                                                   "end_to_end_img_s", "limited_by", "model_only_speedup", "end_to_end_speedup"]), "",
         "## Clock test", "", f"Status: {st.get('status')} {st.get('reason', '')}", "",
         md(T["clock_test"], ["model_id", "params", "core_elasticity", "memory_elasticity", "throughput_follows"])]
    if not CUDA:
        L.insert(1, "\n**Measured on a CPU for testing. These numbers say nothing about a GPU.**\n")
    artifacts.atomic_text(d / "report.md", "\n".join(L))
    print(f"[isolation] report -> {d / 'report.md'}")
    return T


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--sections", nargs="+", default=SECTIONS, choices=SECTIONS)
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--allow_shared", action="store_true")
    ap.add_argument("--analyze_only", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--_worker", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--_group", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--_rep", type=int, default=0, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.dry_run:
        apply_dry_run()
    eb.CFG["warmup_cap_s"] = min(eb.CFG["warmup_cap_s"], CFG["warmup_cap_s"])
    CFG["datasets"] = a.datasets or CFG["datasets"]
    if a.datasets and CFG["pipeline_dataset"] not in a.datasets:
        CFG["pipeline_dataset"] = a.datasets[0]
    if a.repeats:
        CFG["repeats"] = a.repeats
    if a.analyze_only:
        analyze()
        return
    gs = groups(CFG["datasets"])
    if a._worker:
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = True, False
        energy.init_session(dry_run=a.dry_run)
        if a._worker == "model":
            worker_model(next(g for g in gs if g["key"] == a._group), a._rep)
        elif a._worker == "data":
            worker_data(a._rep)
        elif a._worker == "e2e":
            worker_e2e(gs, a._rep)
        else:
            worker_clock(gs)
        return

    os.environ["MEDCOMP_BENCH_RUN"] = f"iso-{int(time.time())}-{os.getpid()}"
    if CFG["repeats"] < 3 and not a.dry_run:
        sys.exit("[isolation] at least 3 fresh-process repeats are required")
    procs, err = eb.other_gpu_processes()
    if procs and not a.allow_shared:
        sys.exit(f"[isolation] other processes are using the GPU {procs}; nothing else may use it")
    if not gs:
        sys.exit(f"[isolation] no models under {config.MODELS_ROOT} for {CFG['datasets']}")
    energy.init_session(idle_seconds=0)
    artifacts.atomic_text(out_dir() / "env.json", json.dumps({**eb.env_info({"clocks_locked": False}), "isolation_config": CFG}, indent=2, default=str))
    passthru = [x for x in sys.argv[1:]]
    cmd = [sys.executable, str(Path(__file__).resolve())] + passthru
    bad = []

    def run(*extra):
        r = subprocess.run(cmd + list(extra))
        if r.returncode != 0:
            bad.append((extra, r.returncode))

    for rep in range(CFG["repeats"]):
        if "data" in a.sections:
            run("--_worker", "data", "--_rep", str(rep))
        if "model" in a.sections:
            have = done("model")
            for i in np.random.default_rng([config.EVAL_SEED, rep]).permutation(len(gs)):
                g = gs[int(i)]
                units = {f"{g['key']}|{it['sig']}|{role}|{bs}|{rep}" for it in g["items"] for role in ("model", "baseline") for bs in CFG["batch_sizes"]}
                if units - have:
                    run("--_worker", "model", "--_group", g["key"], "--_rep", str(rep))
        if "e2e" in a.sections:
            run("--_worker", "e2e", "--_rep", str(rep))
    if "clock" in a.sections:
        run("--_worker", "clock")
    analyze()
    er = read_kind("errors")
    n_err = int((er["run_id"] == os.environ["MEDCOMP_BENCH_RUN"]).sum()) if not er.empty else 0
    if bad or n_err:
        sys.exit(f"[isolation] {n_err} failed measurements, {len(bad)} failed workers {bad}; everything else was measured and kept")


if __name__ == "__main__":
    main()
