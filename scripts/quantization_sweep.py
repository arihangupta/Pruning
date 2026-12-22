#!/usr/bin/env python3
"""Precision sweep for every fp32 source model (review Section 3.9).

For each fp32 torch_eager source (baseline, baseline_ft, each pruned ratio, each KD student) walk
config.SWEEP: fp32 -> fp16 -> bf16 (torch_eager) -> int8 (TensorRT; torch_cpu INT8 if TensorRT is not
installed) -> int4 (ViT: torchao;
ResNet-50: simulated per-channel int4 weights, accuracy only). Missing variants are built with shared/quantize.py
(existing ones are reused). Each step is evaluated through its real backend (shared/bootstrap.py, the
same cached predictions bootstrap_eval.py uses) and compared with the fp32 source by paired bootstrap:
delta macro AUC / accuracy with 95% CIs.

Non-inferiority: a precision is non-inferior if the lower CI bound of delta macro AUC is above
-config.NONINFERIORITY_MARGIN_AUC (default 0.01 = 1 percentage point). The 'most aggressive non-inferior
precision' is the last step in the sweep order that is non-inferior.

Outputs: results_v2/quantization/sweep.csv (one row per source x precision x metric),
         results_v2/quantization/sweep_summary.csv (one row per source)

    python quantization_sweep.py [--datasets ...] [--family cnn|vit|all] [--models <fp32 source ids>]
                                 [--margin 0.01] [--no_build] [--dry_run]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import artifacts, bootstrap, config, energy, quantize  # noqa: E402


def find_variant(metas_by_chain, src, prec, backend):
    """Artifact of `src` at (prec, backend); INT8 falls back to the torch_cpu artifact."""
    cands = metas_by_chain.get((src["source_arch"], artifacts.base_chain(src["method_chain"]), src["seed"]), [])
    if prec == "fp32" and backend == "torch_eager":
        return src
    for m in cands:
        if m["precision"] == prec and m["backend"] == backend:
            return m
    if prec == "int8" and backend == "tensorrt":
        for m in cands:
            if m["precision"] == "int8" and m["backend"] == "torch_cpu":
                return m
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=config.DATASETS)
    ap.add_argument("--family", default="all", choices=["all", "cnn", "vit"])
    ap.add_argument("--models", nargs="+", default=None, help="exact fp32 source model ids")
    ap.add_argument("--margin", type=float, default=config.NONINFERIORITY_MARGIN_AUC)
    ap.add_argument("--n_bootstrap", type=int, default=config.N_BOOTSTRAP)
    ap.add_argument("--no_build", action="store_true", help="only use variants that already exist")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    mb, nb, calib_n = None, a.n_bootstrap, None
    if a.dry_run:
        mb, nb, calib_n = config.DRY_RUN_BATCHES, 50, 64
        config.enable_dry_run()
    if not a.no_build:
        energy.init_session(dry_run=a.dry_run)
    boot_dir = config.RESULTS_ROOT / "bootstrap"
    out = config.RESULTS_ROOT / "quantization"
    out.mkdir(parents=True, exist_ok=True)
    rows, summary = [], []
    for ds in a.datasets:
        sources = artifacts.select(ds, a.family, a.models, fp32_sources_only=True)
        if not a.no_build:
            wanted = []
            for prec, backend in config.SWEEP[1:]:
                mode = "int4wo" if backend == "torchao_gpu" else None
                wanted.append(f"{mode}:{backend}" if mode else f"{prec}:{backend}")
            for s in sources:
                quantize.make_variants(Path(s["_dir"]), only=wanted, calib_n=calib_n)
        by_chain = {}
        for m in artifacts.list_metas(ds):
            by_chain.setdefault((m["source_arch"], artifacts.base_chain(m["method_chain"]), m["seed"]), []).append(m)
        for s in sources:
            fam = {(p, b) for p, b, _ in config.variants_for(s["arch"]["family"])} | {("fp32", "torch_eager")}
            steps = [(p, b, find_variant(by_chain, s, p, b)) for p, b in config.SWEEP if (p, b) in fam]
            present = [m for _, _, m in steps if m is not None]
            bootstrap.ensure_preds(present, boot_dir, nb, mb, boot_dir / f"{ds}_status.csv")
            zs = bootstrap.preds_path(boot_dir, ds, s["model_id"])
            if not zs.exists():
                continue
            z0 = np.load(zs)
            best, chain, sim_ni = "fp32", [], None
            for i, (prec, backend, m) in enumerate(steps):
                simulated = backend in config.ACCURACY_ONLY_BACKENDS
                prec = f"{prec} (simulated)" if simulated else prec
                base = {"dataset": ds, "source_model": s["model_id"], "step": i, "precision": prec, "simulated": simulated,
                        "requested_backend": backend}
                if m is None or not bootstrap.preds_path(boot_dir, ds, m["model_id"]).exists():
                    rows.append({**base, "status": "unavailable"})
                    chain.append(f"{prec}:n/a")
                    continue
                z = np.load(bootstrap.preds_path(boot_dir, ds, m["model_id"]))
                ni = None
                for r in bootstrap.paired(z, z0):
                    r = {**base, "status": "ok", "model_id": m["model_id"], "backend": m["backend"],
                         "fallback_reason": m.get("fallback_reason", ""), **r}
                    if r["metric"] == "auc_macro":
                        ni = bool(r["ci_low"] > -a.margin) if i else True
                        r["noninferior"] = ni
                    rows.append(r)
                if simulated:                       # a what-if, never the recommended deployable precision
                    sim_ni = ni
                elif ni and i:
                    best = f"{prec}:{m['backend']}"
                chain.append(f"{prec}:{'NI' if ni else 'inferior'}")
            summary.append({"dataset": ds, "source_model": s["model_id"], "margin_auc": a.margin,
                            "most_aggressive_noninferior": best, "simulated_int4_noninferior": sim_ni, "sweep": " -> ".join(chain)})
    pd.DataFrame(rows).to_csv(out / "sweep.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "sweep_summary.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False) if summary else "no sources found")


if __name__ == "__main__":
    main()
