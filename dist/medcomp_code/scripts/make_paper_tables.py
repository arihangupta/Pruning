#!/usr/bin/env python3
"""Paper tables (review Section 9.2), written as CSV and markdown to results_v2/tables/.

main_results_<ds>.{csv,md}  one row per dataset x model (source arch x method chain x precision x backend x seed):
    accuracy and macro AUC with 95% CI (bootstrap_eval); delta macro AUC vs the matched baseline with CI and
    Holm p (and, for KD students, vs the student-architecture baseline); params, weight bytes, FLOPs (meta);
    saturation throughput, throughput at the reference bs, bs=1 latency p50/p95, device memory (efficiency_bench);
    target vs achieved prune ratio and the % of conv/linear weights really stored at each precision;
    energy per image (J, mean [95% CI]); compression energy; predictions to energy parity [95% CI] (parity_analysis).
    GPU rows use bs = config.PARITY['ref_batch_size_gpu'] (32), torch_cpu rows bs = ref_batch_size_cpu (8).
methods_config.{csv,md}     every compression setting ACTUALLY USED, read from the models' meta.json where it is
    recorded (source 'meta') and from config.py otherwise (source 'config'), plus hardware/software from env.json.
precision_sweep.{csv,md}    quantization_sweep.py: delta macro AUC [CI] per step and the most aggressive
    non-inferior precision per source model.

    python make_paper_tables.py [--datasets ...] [--dry_run]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import config, results  # noqa: E402


def fmt_ci(p, lo, hi, d=3):
    if p is None or not np.isfinite(p):
        return ""
    s = f"{p:.{d}f}"
    if lo is not None and hi is not None and np.isfinite(lo):
        s += f" [{lo:.{d}f}, {hi:.{d}f}]" if np.isfinite(hi) else f" [{lo:.{d}f}, inf]"
    return s


def fmt_sci(p, lo=None, hi=None):
    if p is None or not np.isfinite(p):
        return ""
    s = f"{p:.3g}"
    if lo is not None and np.isfinite(lo):
        s += f" [{lo:.3g}, {hi:.3g}]" if np.isfinite(hi) else f" [{lo:.3g}, inf]"
    return s


def rnd(v, d=3):
    return round(float(v), d) if v is not None and np.isfinite(float(v)) else None


def write(df: pd.DataFrame, name: str, out: Path):
    df.to_csv(out / f"{name}.csv", index=False)
    try:
        (out / f"{name}.md").write_text(df.to_markdown(index=False))
    except ImportError:
        (out / f"{name}.md").write_text("(install `tabulate` for markdown)\n")


def main_results(ds: str) -> pd.DataFrame:
    metas = results.metas(ds)
    if not metas:
        return pd.DataFrame()
    b = config.RESULTS_ROOT / "bootstrap"
    ci = results.read_csv(b / f"{ds}_ci.csv")
    pairs = results.read_csv(b / f"{ds}_paired.csv")
    st = results.read_csv(results.eff_dir() / "static_metrics.csv")
    ts = results.read_csv(results.eff_dir() / "timing_summary.csv")
    es = results.read_csv(results.eff_dir() / "energy_summary.csv")
    sat = results.read_csv(results.eff_dir() / "saturation.csv")
    par = results.read_csv(config.RESULTS_ROOT / "parity" / "parity.csv")
    acc_m = results.accuracy_metric(ds)

    def sel(df, mid, **kw):
        if df.empty:
            return df
        g = df[(df["dataset"] == ds) & (df["model_id"] == mid)] if "dataset" in df else df[df["model_id"] == mid]
        if "compiled" in g:
            g = g[g["compiled"].fillna("") == ""]
        for k, v in kw.items():
            if k in g:
                g = g[g[k] == v]
        if "threads" in g and g["threads"].notna().any():
            g = g[g["threads"] == g["threads"].max()]
        return g

    def val(g, col):
        return float(g[col].iloc[0]) if not g.empty and col in g and pd.notna(g[col].iloc[0]) else np.nan

    rows = []
    for mid, m in sorted(metas.items()):
        bs = config.PARITY["ref_batch_size_cpu"] if m["backend"] == "torch_cpu" else config.PARITY["ref_batch_size_gpu"]
        r = {"dataset": ds, "model_id": mid, "family": results.family(m), "source_arch": m["source_arch"],
             "method_chain": m["method_chain"], "precision": m["precision"], "backend": m["backend"] + (" (accuracy only)" if m.get("simulated") else ""), "seed": m["seed"],
             "target_prune_ratio": m.get("target_prune_ratio"), "achieved_unit_ratio": rnd(m.get("achieved_unit_ratio")),
             "param_reduction_pct": rnd(m.get("param_reduction_pct"), 1), "accuracy_metric": results.accuracy_label(ds)}
        for label, metric in (("accuracy", acc_m), ("macro_auc", "auc_macro")):
            g = ci[(ci["model_id"] == mid) & (ci["metric"] == metric)] if not ci.empty else ci
            r[label] = fmt_ci(val(g, "point"), val(g, "ci_low"), val(g, "ci_high"))
        for kind, col in (("baseline", "delta_auc_vs_baseline"), ("student_arch_baseline", "delta_auc_vs_student_baseline")):
            g = pairs[(pairs["model_id"] == mid) & (pairs["metric"] == "auc_macro") & (pairs["reference_kind"] == kind)] if not pairs.empty else pairs
            if g.empty and kind == "baseline" and not pairs.empty and results.method_of(m) == "baseline":
                # precision-only variants: the matched baseline IS the fp32 source, stored under that kind
                g = pairs[(pairs["model_id"] == mid) & (pairs["metric"] == "auc_macro") & (pairs["reference_kind"] == "fp32_source")]
            r[col] = fmt_ci(val(g, "diff"), val(g, "ci_low"), val(g, "ci_high"))
            r[col.replace("delta", "p_holm")] = (f"{val(g, 'p_holm'):.3g}" if np.isfinite(val(g, "p_holm")) else "")
        r.update(params=m.get("params"), weight_MB=round(m["weight_bytes"] / 2 ** 20, 2) if m.get("weight_bytes") and not m.get("simulated") else None,
                 weight_pct_by_precision=", ".join(f"{k} {v:.1f}%" for k, v in (m.get("weight_pct_by_precision") or {}).items()),
                 GFLOPs=round(m["flops"] / 1e9, 3) if m.get("flops") else None, bs=bs)
        r["saturation_throughput_img_s"] = fmt_sci(val(sel(sat, mid), "saturation_throughput_img_s_median"))
        r["saturation_bs"] = val(sel(sat, mid), "saturation_batch_size_median")
        r["throughput_img_s"] = fmt_sci(val(sel(ts, mid, batch_size=bs), "throughput_img_s_median"))
        g1 = sel(ts, mid, batch_size=1)
        r["latency_ms_p50"], r["latency_ms_p95"] = fmt_sci(val(g1, "latency_ms_p50_median")), fmt_sci(val(g1, "latency_ms_p95_median"))
        r["device_memory_MB_bs32"] = val(sel(st, mid), f"device_memory_MB_bs{config.PARITY['ref_batch_size_gpu']}")
        ge = sel(es, mid, batch_size=bs)
        r["energy_per_image_J"] = fmt_sci(val(ge, "energy_per_image_J_mean"), val(ge, "energy_per_image_J_ci_low"),
                                          val(ge, "energy_per_image_J_ci_high"))
        r["compression_energy_kJ"] = fmt_sci(m.get("compression_energy_J", np.nan) / 1e3)
        gp = par[(par["dataset"] == ds) & (par["model_id"] == mid)] if not par.empty else par
        if not gp.empty and "predictions_to_energy_parity" in gp:
            status = gp["parity_status"].iloc[0]
            r["predictions_to_energy_parity"] = (fmt_sci(val(gp, "predictions_to_energy_parity"), val(gp, "parity_ci_low"),
                                                         val(gp, "parity_ci_high")) if status == "parity" else status)
        else:
            r["predictions_to_energy_parity"] = "" if gp.empty else gp["parity_status"].iloc[0]
        r["fallback_reason"] = m.get("fallback_reason", "")
        rows.append(r)
    return pd.DataFrame(rows)


def uniq(values) -> str:
    out = sorted({json.dumps(v, sort_keys=True, default=str) for v in values if v not in (None, "", {})})
    return "; ".join(o.strip('"') for o in out)


def methods_config(datasets) -> pd.DataFrame:
    ms = [m for ds in datasets for m in results.metas(ds).values()]
    rows = []

    def add(cat, setting, value, source):
        if value not in (None, ""):
            rows.append({"category": cat, "setting": setting, "value": value, "source": source})

    pb = sorted({(m["precision"], m["backend"]) for m in ms})
    add("precision", "precision / backend variants", ", ".join(f"{p}/{b}" for p, b in pb), "meta")
    add("precision", "fallbacks", uniq(m.get("fallback_reason") for m in ms), "meta")
    q = [m for m in ms if m["precision"] in ("int8", "int4")]
    add("precision", "INT8/INT4 calibration", uniq({k: (m.get("calibration") or {}).get(k) for k in ("n_images", "split", "method", "calibrator")} for m in q), "meta")
    add("precision", "TensorRT calibrator", config.CALIB["trt_calibrator"], "config")
    add("precision", "ViT CPU INT8 mode", uniq(m.get("quant_mode") for m in q if m["arch"]["family"] != "resnet"), "meta")
    pr = [m for m in ms if m.get("target_prune_ratio") is not None and "+" not in m["method_chain"]]
    add("pruning", "prune ratios", ", ".join(str(r) for r in sorted({m["target_prune_ratio"] for m in pr})), "meta")
    add("pruning", "granularity", uniq(m.get("pruning_granularity") or m.get("pruning_algorithm") for m in pr), "meta")
    add("pruning", "importance criterion (CNN)", uniq(m.get("importance_loss") for m in pr), "meta")
    add("pruning", "importance batches", f"CNN {config.CNN_PRUNE['importance_batches']}, ViT {config.VIT_ONESHOT['importance_batches']}", "config")
    add("pruning", "CNN per-stage calibration", uniq(m.get("calibration") for m in pr if m["arch"]["family"] == "resnet"), "meta")
    add("pruning", "CNN recovery fine-tune", uniq(m.get("finetune") for m in pr if m["arch"]["family"] == "resnet"), "meta")
    add("pruning", "ViT recovery epochs / lr", f"{config.VIT_ONESHOT['recovery_epochs']} / {config.VIT_ONESHOT['recovery_lr']}", "config")
    kd = [m for m in ms if m.get("kd") and "+" not in m["method_chain"]]
    add("kd", "settings (alpha_distill, T, loss, epochs, lr)", uniq(m["kd"] for m in kd), "meta")
    add("kd", "student init", uniq(m.get("student_init") for m in kd), "meta")
    add("kd", "student init weights (ViT)", uniq((m.get("student_init_weights") or {}).get("pretrained_name") for m in kd), "meta")
    ft = [m for m in ms if m["method_chain"] == "baseline_ft"]
    add("control", "extra fine-tune (baseline_ft)", uniq(m.get("finetune") for m in ft), "meta")
    base = [m for m in ms if m["method_chain"] == "baseline" and m["backend"] == "torch_eager"]
    for fam in ("cnn", "vit"):
        add("baseline training", fam, uniq(m.get("train_recipe") for m in base if results.family(m) == fam), "meta")
    add("baseline training", "ViT pretrained weights", uniq(m.get("pretrained_name") for m in base), "meta")
    add("baseline training", "selection metric", config.SELECTION_METRIC, "config")
    add("energy", "compression energy counts selection validation", uniq(m.get("selection_eval_counted") for m in ms), "meta")
    ef = config.EFFICIENCY
    vfile = config.RESULTS_ROOT / "efficiency" / "protocol_validation.json"
    e_min = json.loads(vfile.read_text()).get("energy_min_s", ef["energy_min_s"]) if vfile.exists() else ef["energy_min_s"]
    add("energy", "idle power (s at process start / re-measured every min)", f"{config.ENERGY['idle_seconds']} / {ef['idle_refresh_min']:g}", "config")
    add("energy", "energy window (adaptive)", f"{ef['energy_slice_s']:g} s slices, min {e_min:g} s, +{ef['energy_step_s']:g} s until "
        f"95% CI half-width <= {ef['energy_ci_rel']:.0%} of mean, cap {ef['energy_max_s']:g} s",
        "protocol_validation.json" if vfile.exists() else "config")
    add("efficiency", "batch sizes (GPU timing / GPU energy / CPU)", f"{ef['gpu_batch_sizes']} / {ef['gpu_energy_batch_sizes']} / {ef['cpu_batch_sizes']}", "config")
    add("efficiency", "repeats", f"{ef['repeats']} fresh processes (+ up to {ef['extra_repeats']} if CV > {ef['cv_threshold']:.0%})", "config")
    add("efficiency", "deduplication", "one measurement per shape signature (layer shapes excl. head + precision + backend)", "config")
    add("energy", "parity reference batch size (GPU / CPU)", f"{config.PARITY['ref_batch_size_gpu']} / {config.PARITY['ref_batch_size_cpu']}", "config")
    env = results.env()
    for k in ("gpu_name", "driver", "cuda", "cudnn", "tensorrt", "torch", "timm", "torchao", "codecarbon", "cpu_model",
              "physical_cores", "clocks_locked", "locked_sm_MHz", "codecarbon_country", "codecarbon_region",
              "codecarbon_carbon_intensity_g_per_kWh_median", "git_commit"):
        if k in env and env[k] not in (None, ""):
            add("hardware/software", k, str(env[k]), "env.json")
    add("software (models)", "torch / timm versions used for training", uniq((m.get("torch_version"), m.get("timm_version")) for m in base), "meta")
    return pd.DataFrame(rows)


def precision_sweep() -> pd.DataFrame:
    q = config.RESULTS_ROOT / "quantization"
    sw, sm = results.read_csv(q / "sweep.csv"), results.read_csv(q / "sweep_summary.csv")
    if sw.empty or sm.empty:
        return pd.DataFrame()
    a = sw[sw.get("metric") == "auc_macro"].copy()
    a["cell"] = [fmt_ci(d, lo, hi) + ("" if ni else " (inferior)") if st == "ok" else "n/a"
                 for d, lo, hi, ni, st in zip(a["diff"], a["ci_low"], a["ci_high"], a.get("noninferior", True), a["status"])]
    piv = a.pivot_table(index=["dataset", "source_model"], columns="precision", values="cell", aggfunc="first").reset_index()
    order = [c for c in ["fp32", "fp16", "bf16", "int8", "int4", "int4 (simulated)"] if c in piv]
    piv = piv[["dataset", "source_model"] + order]
    piv.columns = ["dataset", "source_model"] + [f"delta_auc_{p}" for p in order]
    return piv.merge(sm[["dataset", "source_model", "most_aggressive_noninferior", "simulated_int4_noninferior", "margin_auc"]], on=["dataset", "source_model"], how="left")


def isolation_tables() -> dict:
    """Stage 11 in paper form: speedup and energy vs the fp32 baseline of the SAME backend, fixed overhead, saturation, what limits end to end."""
    d = config.RESULTS_ROOT / "isolation"
    r = results.read_csv(d / "ratios.csv")
    if r.empty:
        return {}
    key = ["dataset", "backend", "model_id"]
    big = r.groupby(key)["batch_size"].transform("max")
    out = None
    for tag, g in (("bs1", r[r["batch_size"] == 1]), ("largest_bs", r[r["batch_size"] == big])):
        t = g[key + ["batch_size"]].copy()
        for c in ("speedup", "energy_ratio"):
            t[f"{c}_{tag}"] = [fmt_ci(p, lo, hi, 2) for p, lo, hi in zip(g[c], g[f"{c}_ci_low"], g[f"{c}_ci_high"])]
        t = t.rename(columns={"batch_size": f"batch_{tag}"})
        out = t if out is None else out.merge(t, on=key, how="outer")
    info = r[key + ["source_arch", "method", "ratio", "achieved_unit_ratio", "precision", "baseline"]].drop_duplicates(key)
    out = info.merge(out, on=key, how="left")
    f = results.read_csv(d / "fits.csv")
    if not f.empty:
        f = f.copy()
        f.loc[~f["fit_ok"].astype(bool), ["a_ms", "b_ms_per_image"]] = float("nan")          # a poor fit is not used
        out = out.merge(f[key + ["a_ms", "b_ms_per_image", "fit_ok"]].rename(columns={"a_ms": "fixed_overhead_ms", "b_ms_per_image": "ms_per_image"}), on=key, how="left")
    s = results.read_csv(d / "saturation.csv")
    if not s.empty:
        out = out.merge(s[key + ["not_saturated"]], on=key, how="left")
    e = results.read_csv(d / "end_to_end.csv")
    if not e.empty:
        for p, g in e.groupby("pipeline"):
            g = g.sort_values("batch_size").drop_duplicates(key, keep="last")
            out = out.merge(g[key + ["end_to_end_speedup", "limited_by"]].rename(
                columns={"end_to_end_speedup": f"end_to_end_speedup_{p}", "limited_by": f"limited_by_{p}"}), on=key, how="left")
    return {"isolation_summary": out, "isolation_effects": results.read_csv(d / "effects.csv")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=config.DATASETS)
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        config.enable_dry_run()
    out = config.RESULTS_ROOT / "tables"
    out.mkdir(parents=True, exist_ok=True)
    allr = []
    for ds in a.datasets:
        t = main_results(ds)
        if t.empty:
            continue
        write(t, f"main_results_{ds}", out)
        allr.append(t)
        print(f"[tables] main_results_{ds}: {len(t)} rows")
    if allr:
        write(pd.concat(allr), "main_results_all", out)
    mc = methods_config(a.datasets)
    write(mc, "methods_config", out)
    print(f"[tables] methods_config: {len(mc)} settings")
    ps = precision_sweep()
    if not ps.empty:
        write(ps, "precision_sweep", out)
        print(f"[tables] precision_sweep: {len(ps)} rows")
    for name, t in isolation_tables().items():
        if not t.empty:
            write(t, name, out)
            print(f"[tables] {name}: {len(t)} rows")
    print(f"[tables] -> {out}")


if __name__ == "__main__":
    main()
