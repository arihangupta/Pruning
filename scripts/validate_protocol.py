#!/usr/bin/env python3
"""Validate the abbreviated efficiency protocol against the full one. Run AFTER
`efficiency_bench.py --prepare` and BEFORE the main benchmark.

1. Head-size check (signature deduplication assumes the classification head does not matter): for every
   baseline architecture, the same body with a 7-class and a 14-class head (fp32, torch_eager, random
   weights) is measured alternately (A B A B A B): bs=32 throughput, bs=1 latency p50, bs=32 energy/image.
   Pass if every |difference| < config.PROTOCOL_VALIDATION['head_check_max_diff_pct'] (1%).
2. ~10 unique signatures are selected (smallest to largest by weight size; CNN and ViT; fp32, fp16, int8)
   and measured with BOTH protocols by efficiency_bench.py (fresh processes, randomized order):
     adaptive  the main protocol (config.EFFICIENCY: adaptive warmup/energy windows, 3 repeats)
     full      config.EFFICIENCY_FULL: fixed 60 s energy windows, 5 repeats, 60 s warmup cap, 5 s timing
3. Per variant: % difference (adaptive - full) / full in throughput (every bs), bs=1 latency p50 and energy
   per image (bs 1 and 32), plus the max and mean absolute difference. If any exceeds max_diff_pct (3%),
   the energy minimum window is raised to fallback_energy_min_s (20 s), the adaptive run is repeated and
   compared again. The chosen window is written to results_v2/efficiency/protocol_validation.json, which
   the main benchmark reads.

Outputs: results_v2/efficiency/{protocol_validation.json, protocol_validation.csv, protocol_validation.md,
         head_check.csv, validation/<protocol>/...}

    python validate_protocol.py [--n 10] [--skip_head_check] [--lock_clocks] [--allow_shared] [--dry_run]
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import efficiency_bench as eb  # noqa: E402
from shared import artifacts, config, energy, models, signature  # noqa: E402

PV = dict(config.PROTOCOL_VALIDATION)
BYTES = {"fp32": 4, "amp_fp16": 4, "fp16": 2, "bf16": 2, "int8": 1, "int4": 0.5}


def prec_group(p: str):
    return {"fp32": "fp32", "amp_fp16": None, "fp16": "fp16", "bf16": None, "int8": "int8", "int4": None}.get(p)


def select_variants(t: pd.DataFrame, n: int) -> pd.DataFrame:
    """Smallest and largest representative of each (family, precision group), trimmed to n while always
    keeping the overall smallest and largest. GPU backends are preferred; torch_cpu fills int8 only when no
    GPU int8 backend was built."""
    r = eb.representatives(t).copy()
    r["family2"] = np.where(r["family"] == "resnet", "cnn", "vit")
    r["pgroup"] = r["run_precision"].map(prec_group)
    r = r[r["pgroup"].notna() & r["params"].notna()]
    gpu = r[r["backend"] != "torch_cpu"]
    if gpu.empty or not (gpu["pgroup"] == "int8").any():
        r = pd.concat([gpu, r[(r["backend"] == "torch_cpu") & (r["pgroup"] == "int8")]])
    else:
        r = gpu
    if r.empty:
        return r
    r["weight_size"] = r["params"].astype(float) * r["run_precision"].map(BYTES)
    picks = []
    for _, g in r.groupby(["family2", "pgroup"]):
        g = g.sort_values("weight_size")
        picks += [g.index[0], g.index[-1]]
    sel = r.loc[list(dict.fromkeys(picks))].sort_values("weight_size")
    while len(sel) > n:                    # drop the middle-sized one, keep both extremes
        sel = sel.drop(sel.index[len(sel) // 2])
    return sel


def run_protocol(name: str, sigs_file: Path, extra: list, args) -> Path:
    cmd = [sys.executable, str(Path(eb.__file__).resolve()), "--protocol", name.split("_")[0],
           "--out_subdir", f"validation/{name}", "--signatures_file", str(sigs_file), "--timing_energy_only",
           "--datasets", *args.datasets] + extra
    if args.dry_run:
        cmd.append("--dry_run")
    if args.allow_shared:
        cmd.append("--allow_shared")
    print(f"===== validation: {name} =====", flush=True)
    subprocess.run(cmd, check=True)
    return eb.eff_root() / "validation" / name / "measurement_summary.csv"


def compare(a_csv: Path, f_csv: Path, label: dict) -> pd.DataFrame:
    a, f = pd.read_csv(a_csv), pd.read_csv(f_csv)
    m = a.merge(f, on=["signature", "kind", "batch_size"], suffixes=("_adaptive", "_full"))
    rows = []
    for _, r in m.iterrows():
        mets = [("throughput_img_s", "throughput")] if r["kind"] == "timing" else [("energy_per_image_J", "energy_per_image")]
        if r["kind"] == "timing" and r["batch_size"] == 1:
            mets.append(("latency_ms_p50", "latency_p50"))
        for col, metric in mets:
            va, vf = r.get(f"{col}_median_adaptive"), r.get(f"{col}_median_full")
            d = (va - vf) / vf * 100 if vf and not (pd.isna(va) or pd.isna(vf)) else math.nan
            rows.append({"signature": r["signature"], "variant": label.get(r["signature"], ""), "metric": metric,
                         "batch_size": r["batch_size"], "adaptive": va, "full": vf, "diff_pct": d,
                         "n_reps_adaptive": r.get("n_reps_adaptive"), "n_reps_full": r.get("n_reps_full")})
    return pd.DataFrame(rows)


def stats_of(c: pd.DataFrame) -> dict:
    d = c["diff_pct"].abs().dropna()
    return {"max_abs_diff_pct": float(d.max()) if len(d) else None, "mean_abs_diff_pct": float(d.mean()) if len(d) else None,
            "n_comparisons": int(len(d)), "passed": bool(len(d) and d.max() <= PV["max_diff_pct"])}


# ---------------------------------------------------------------------------
# Head-size check
# ---------------------------------------------------------------------------
def head_check(datasets, dry_run: bool) -> pd.DataFrame:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    archs = {}
    for ds in datasets:
        for m in artifacts.list_metas(ds):
            if m["method_chain"] == "baseline" and m["precision"] == "fp32" and m["backend"] == "torch_eager":
                archs.setdefault(m["source_arch"], m["arch"])
    if not archs:   # no artifacts yet: the architectures as configured
        archs = {"resnet50": models.arch_resnet(7)}
        archs.update({a.replace("_patch16_224", ""): models.arch_timm_vit(a, 7) for a in config.VIT_ARCHS})
    sizes = (7, 14)
    torch.backends.cudnn.benchmark = True
    rows = []
    for name, arch in archs.items():
        mods = {}
        for nc in sizes:
            a = dict(arch, num_classes=nc)
            net = models.build(a).to(dev).eval()
            mods[nc] = (lambda net_: (lambda x: _infer(net_, x)))(net)
        print(f"[head_check] {name}: body {signature.body_hash(arch)[0]}", flush=True)
        for alt in range(3 if not dry_run else 1):
            for nc in sizes:
                fn = mods[nc]
                x32 = torch.randn(eb.CFG["profile_bs"] if dry_run else 32, 3, config.IMG_SIZE, config.IMG_SIZE, device=dev)
                x1 = x32[:1].contiguous()
                eb.warmup(fn, x32, dev)
                t = eb.autorange(fn, x32, torch.get_num_threads())
                eb.warmup(fn, x1, dev)
                lat = eb.latency(fn, x1, dev, eb.CFG["latency_iters"])
                er = energy.sliced_energy(lambda: fn(x32), x32.shape[0], domain="gpu" if dev.type == "cuda" else "cpu",
                                          min_s=eb.CFG["energy_min_s"], step_s=eb.CFG["energy_step_s"],
                                          max_s=eb.CFG["energy_max_s"], slice_s=eb.CFG["energy_slice_s"],
                                          ci_rel=eb.CFG["energy_ci_rel"], name=f"head:{name}:{nc}")
                rows.append({"arch": name, "num_classes": nc, "alternation": alt, "throughput_img_s": t["throughput_img_s"],
                             "latency_ms_p50": lat["latency_ms_p50"], "energy_per_image_J": er["energy_per_image_J"],
                             "batch_size": x32.shape[0]})
        del mods
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    raw = pd.DataFrame(rows)
    out = []
    for name, g in raw.groupby("arch"):
        for col in ("throughput_img_s", "latency_ms_p50", "energy_per_image_J"):
            a, b = g.loc[g["num_classes"] == 7, col].median(), g.loc[g["num_classes"] == 14, col].median()
            d = (b - a) / a * 100 if a and not (pd.isna(a) or pd.isna(b)) else math.nan
            out.append({"arch": name, "metric": col, "head7": a, "head14": b, "diff_pct": d,
                        "within_run_cv_pct": float(g[col].std() / g[col].mean() * 100) if g[col].notna().sum() > 1 else math.nan,
                        "passed": bool(abs(d) < PV["head_check_max_diff_pct"]) if not math.isnan(d) else None})
    return pd.DataFrame(out)


def _infer(net, x):
    with torch.inference_mode():
        return net(x)


# ---------------------------------------------------------------------------
def _fmt(v):
    return "n/a" if v is None else f"{v:.2f}"


def write_report(res: dict, comp: pd.DataFrame, head: pd.DataFrame):
    root = eb.eff_root()
    (root / "protocol_validation.json").write_text(json.dumps(res, indent=2, default=str))
    comp.to_csv(root / "protocol_validation.csv", index=False)
    lines = ["# Efficiency protocol validation", "",
             f"Adaptive vs full protocol on {res['n_variants']} unique signatures.", ""]
    for k in ("first", "revalidated"):
        if res.get(k):
            s = res[k]
            lines.append(f"- {k} (energy minimum window {s['energy_min_s']} s): max |diff| "
                         f"{_fmt(s['max_abs_diff_pct'])} %, mean |diff| {_fmt(s['mean_abs_diff_pct'])} %, "
                         f"{'PASSED' if s['passed'] else 'FAILED'} (threshold {PV['max_diff_pct']} %)")
    lines += ["", f"Energy minimum window adopted for the main benchmark: **{res['energy_min_s']} s**", ""]
    if not head.empty:
        lines += ["## Head-size check (7 vs 14 classes)", "", head.to_markdown(index=False, floatfmt=".3g"), ""]
    if not comp.empty:
        for run, g in comp.groupby("run", sort=False):
            per = g.groupby(["variant", "metric"])["diff_pct"].apply(lambda s: s.abs().max()).unstack()
            lines += [f"## Max |% difference| per variant ({run} run)", "", per.to_markdown(floatfmt=".2f"), ""]
    (root / "protocol_validation.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=config.DATASETS)
    ap.add_argument("--n", type=int, default=PV["n_variants"])
    ap.add_argument("--skip_head_check", action="store_true")
    ap.add_argument("--allow_shared", action="store_true")
    ap.add_argument("--lock_clocks", action="store_true", help="persistence mode + nvidia-smi -lgc for the whole validation")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--_head_worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.dry_run:
        config.enable_dry_run()
        eb.apply_dry_run()
    root = eb.eff_root()
    root.mkdir(parents=True, exist_ok=True)
    if args._head_worker:      # own process, so this process never holds a CUDA context during the benchmarks
        energy.init_session(dry_run=args.dry_run)
        head_check(args.datasets, args.dry_run).to_csv(root / "head_check.csv", index=False)
        return
    t = eb.variant_table(args.datasets)
    if t.empty:
        sys.exit("no artifacts: train, then run efficiency_bench.py --prepare first")

    clock = eb.lock_clocks() if args.lock_clocks else {"clocks_locked": False, "clock_lock_error": "not requested"}
    try:
        head = pd.DataFrame()
        if not args.skip_head_check:
            print("===== head-size check =====", flush=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_head_worker", "--datasets", *args.datasets]
                           + (["--dry_run"] if args.dry_run else []), check=True)
            head = pd.read_csv(root / "head_check.csv")
        validate(args, t, root, head, clock)
    finally:
        if clock.get("clocks_locked"):
            eb.unlock_clocks()


def validate(args, t, root, head, clock):
    sel = select_variants(t, args.n)
    label = dict(zip(sel["signature"], sel["measured_model_id"] + " (" + sel["measured_on_dataset"] + ")"))
    f = root / "validation" / "selected_signatures.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(sorted(sel["signature"])))
    sel.drop(columns=[c for c in ("_dir", "measured_dir") if c in sel]).to_csv(root / "validation" / "selected.csv", index=False)
    print(f"[validate] {len(sel)} signatures:\n" + "\n".join(f"  {s}  {label[s]}" for s in sel["signature"]))

    full = run_protocol("full", f, [], args)
    first_min = eb.CFG["energy_min_s"]
    adaptive = run_protocol("adaptive", f, ["--energy_min_s", str(first_min)], args)
    comp = compare(adaptive, full, label).assign(run="first")
    res = {"n_variants": len(sel), "signatures": sorted(sel["signature"]), "energy_min_s": first_min, **clock,
           "first": {**stats_of(comp), "energy_min_s": first_min},
           "head_check_passed": bool(head["passed"].dropna().all()) if not head.empty else None,
           "head_check_max_abs_diff_pct": float(head["diff_pct"].abs().max()) if not head.empty else None}
    if not res["first"]["passed"]:
        fb = PV["fallback_energy_min_s"] if not args.dry_run else first_min * 2
        a2 = run_protocol("adaptive_min20", f, ["--energy_min_s", str(fb)], args)
        c2 = compare(a2, full, label).assign(run="revalidated")
        res["revalidated"] = {**stats_of(c2), "energy_min_s": fb}
        res["energy_min_s"] = fb
        comp = pd.concat([comp, c2])
    write_report(res, comp, head)


if __name__ == "__main__":
    main()
