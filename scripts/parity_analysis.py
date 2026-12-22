#!/usr/bin/env python3
"""Predictions to energy parity (review Section 6; replaces the legacy "break-even" estimates).

    predictions_to_energy_parity = compression_energy_J / (E_img(reference) - E_img(model))

* E_img: idle-subtracted NVML energy per image from efficiency_bench.py (results_v2/efficiency/energy.csv),
  at the reference batch size config.PARITY['ref_batch_size_gpu'] (default 32; torch_cpu rows use
  ref_batch_size_cpu). Nothing comes from the old 100-batch quick estimates.
* reference: the matched baseline at fp32 on the SAME backend and seed (shared/results.reference_id).
  ViT KD students are compared with their teacher's baseline. Comparisons never cross backends.
* compression_energy_J: from the model's meta.json; for a chain it is the sum of its steps (e.g. pruning +
  recovery + selection validation + INT8 calibration/engine build). The 'incremental' columns subtract the
  reference's own compression energy (e.g. the FP32 TensorRT engine build every TRT model pays).
* Denominator <= 0 -> parity_status "no parity" (the compressed model never pays back).
* CI: bootstrap over repeat-level energy estimates (paired by repeat when both models have the same
  repeats, since efficiency_bench interleaves models within each repeat). Resamples with no parity count
  as +inf, so the upper bound can be inf. Compression energy is a single measurement and has no CI.
* All method chains are included: precision-only, pruning, pruning+KD, KD, the extra fine-tuning control,
  and every combination with fp16/bf16/int8/int4.

Output: results_v2/parity/parity.csv

    python parity_analysis.py [--datasets ...] [--dry_run]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import config, results  # noqa: E402


def parity_rows(ds: str) -> list:
    metas = results.metas(ds)
    reps = results.energy_reps(ds)
    if reps.empty:
        print(f"[parity] {ds}: no energy rows in {results.eff_dir() / 'energy.csv'} (run efficiency_bench.py)")
        return []
    by_model = {mid: g for mid, g in reps.groupby("model_id")}
    raw = config.PARITY["energy_column"].endswith("_raw")
    ecomp_key = "compression_energy_J_raw" if raw else "compression_energy_J"
    rng = np.random.default_rng(config.EVAL_SEED)
    nb = config.PARITY["n_boot"]
    rows = []
    for mid, m in sorted(metas.items()):
        if m["backend"] in config.ACCURACY_ONLY_BACKENDS:   # simulated int4 has no energy
            continue
        ref = results.reference_id(m, metas)
        if ref == mid or mid not in by_model:          # the reference itself, or not benchmarked
            continue
        if ref is None:
            if results.method_of(m) == "baseline" and m["precision"] == "fp32":
                continue                               # an fp32 baseline on its own backend: nothing to compare
            rows.append({"dataset": ds, "model_id": mid, "family": results.family(m), "source_arch": m["source_arch"],
                         "method": results.method_of(m), "method_chain": m["method_chain"], "precision": m["precision"],
                         "backend": m["backend"], "seed": m["seed"], "reference_model": None,
                         "parity_status": f"not measured (no fp32 baseline on {m['backend']})"})
            continue
        a, b = by_model[mid], by_model.get(ref)
        row = {"dataset": ds, "model_id": mid, "family": results.family(m), "source_arch": m["source_arch"],
               "method": results.method_of(m), "method_chain": m["method_chain"], "precision": m["precision"],
               "backend": m["backend"], "seed": m["seed"], "reference_model": ref,
               "batch_size": int(a["batch_size"].iloc[0]), "energy_column": config.PARITY["energy_column"],
               "n_reps": int(a["e"].notna().sum()), "n_reps_ref": 0 if b is None else int(b["e"].notna().sum())}
        e_comp = float(m.get(ecomp_key, np.nan))
        e_comp_ref = float(metas[ref].get(ecomp_key, 0.0) or 0.0)
        row.update(compression_energy_J=e_comp, compression_energy_J_incremental=e_comp - e_comp_ref,
                   selection_eval_energy_J=m.get("selection_eval_energy_J"),
                   selection_eval_counted=m.get("selection_eval_counted"))
        if b is None or row["n_reps_ref"] == 0 or row["n_reps"] == 0:
            rows.append({**row, "parity_status": "not measured (reference missing)"})
            continue
        ea, eb = a.set_index("rep")["e"], b.set_index("rep")["e"]
        row.update(e_img_J=float(ea.mean()), e_img_ref_J=float(eb.mean()))
        delta = row["e_img_ref_J"] - row["e_img_J"]
        common = sorted(set(ea.dropna().index) & set(eb.dropna().index))
        if len(common) >= 2 and len(common) == len(ea.dropna()) == len(eb.dropna()):
            d = (eb[common] - ea[common]).values          # paired by repeat
            boot_d = results.boot_mean(d, nb, rng)
            row["ci_method"] = "bootstrap_paired_by_repeat"
        else:
            boot_d = results.boot_mean(eb.values, nb, rng) - results.boot_mean(ea.values, nb, rng)
            row["ci_method"] = "bootstrap_independent"
        row["delta_e_img_J"] = delta
        row["delta_e_img_ci_low"], row["delta_e_img_ci_high"] = results.ci(boot_d)
        row["energy_saving_pct"] = 100.0 * delta / row["e_img_ref_J"] if row["e_img_ref_J"] else np.nan
        for suffix, ec in (("", e_comp), ("_incremental", e_comp - e_comp_ref)):
            if not np.isfinite(ec) or not np.isfinite(delta):
                row[f"parity{suffix}"] = np.nan
                row[f"parity{suffix}_status"] = "not measured"
                continue
            p = ec / delta if delta > 0 else np.inf
            boot_p = np.where(boot_d > 0, ec / np.where(boot_d > 0, boot_d, 1.0), np.inf)
            boot_p = np.where(np.isnan(boot_d), np.nan, boot_p)
            row[f"predictions_to_energy_parity{suffix}"] = p
            row[f"parity{suffix}_ci_low"], row[f"parity{suffix}_ci_high"] = results.ci(boot_p)
            row[f"parity{suffix}_status"] = "parity" if delta > 0 else "no parity"
            row[f"frac_boot_no_parity{suffix}"] = float(np.mean(~(boot_d > 0)))
        row["parity_status"] = row.get("parity_status", "parity" if delta > 0 else "no parity")
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=config.DATASETS)
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        config.enable_dry_run()
    rows = []
    for ds in a.datasets:
        rows += parity_rows(ds)
    out = config.RESULTS_ROOT / "parity"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "parity.csv", index=False)
    if df.empty:
        print("[parity] nothing to report")
        return
    show = ["dataset", "model_id", "e_img_J", "e_img_ref_J", "compression_energy_J", "predictions_to_energy_parity",
            "parity_ci_low", "parity_ci_high", "parity_status"]
    print(df[[c for c in show if c in df]].to_string(index=False, max_rows=40))
    print(f"[parity] {len(df)} rows -> {out / 'parity.csv'}")


if __name__ == "__main__":
    main()
