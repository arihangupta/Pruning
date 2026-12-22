#!/usr/bin/env python3
"""Accuracy evaluation with bootstrap statistics for every artifact (review Section 4; replaces the
legacy CNN_/ViT_bootstrap_ci.py, now in legacy/). Implementation: shared/bootstrap.py.

  * real test set, each model through its actual backend/precision (INT8 = real TensorRT/CPU INT8)
  * point estimates + 95% percentile CIs, 2000 resamples (per-model subprocess isolation + OOM retry)
  * paired bootstrap CIs / p-values vs each model's matched references, Holm-adjusted per dataset x metric
  * optional paired DeLong per class (OvR) / per label (--delong or config.DELONG)
  * mean +- SD across TRAIN_SEEDS when more than one seed exists

Outputs: results_v2/bootstrap/{preds/<ds>/<model_id>.npz, <ds>_ci.csv, <ds>_paired.csv, <ds>_delong.csv, <ds>_across_seeds.csv}

    python bootstrap_eval.py [--datasets ...] [--family cnn|vit|all] [--models <ids>] [--n_bootstrap 2000] [--delong] [--dry_run]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import artifacts, bootstrap, config  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=config.DATASETS)
    ap.add_argument("--family", default="all", choices=["all", "cnn", "vit"])
    ap.add_argument("--models", nargs="+", default=None, help="exact model ids")
    ap.add_argument("--n_bootstrap", type=int, default=config.N_BOOTSTRAP)
    ap.add_argument("--delong", action="store_true", default=config.DELONG)
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    mb, nb = None, a.n_bootstrap
    if a.dry_run:
        mb, nb = config.DRY_RUN_BATCHES, 50
        config.enable_dry_run()
    out = config.RESULTS_ROOT / "bootstrap"
    out.mkdir(parents=True, exist_ok=True)
    missing = []
    for ds in a.datasets:
        metas = artifacts.select(ds, a.family, a.models)
        if not metas:
            print(f"[bootstrap] {ds}: no artifacts under {config.MODELS_ROOT}")
            continue
        ci, pairs, dl, seeds = bootstrap.evaluate_all(metas, out, ds, nb, mb, a.delong)
        ci.to_csv(out / f"{ds}_ci.csv", index=False)
        pairs.to_csv(out / f"{ds}_paired.csv", index=False)
        if a.delong:
            dl.to_csv(out / f"{ds}_delong.csv", index=False)
        if not seeds.empty:
            seeds.to_csv(out / f"{ds}_across_seeds.csv", index=False)
        missing += [f"{ds}/{m['model_id']}" for m in metas if not bootstrap.preds_path(out, ds, m["model_id"]).exists()]
        print(f"[bootstrap] {ds}: {ci['model_id'].nunique() if not ci.empty else 0} models -> {out}")

    if missing:
        sys.exit(f"[bootstrap] {len(missing)} models could not be evaluated (see <ds>_status.csv): {missing[:10]}")


if __name__ == "__main__":
    main()
