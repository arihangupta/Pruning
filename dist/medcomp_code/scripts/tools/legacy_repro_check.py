#!/usr/bin/env python3
"""OPTIONAL legacy reproduction check (reads legacy data, checkpoints and results; writes only to *_repro roots).

Confirms the refactor did not change CNN baseline behaviour, in three steps for one dataset:
  A. the legacy reported result: PruneAndTrain/CNN/CNN_exp1/<ds>_224_summary.csv (loss, acc, macro AUC);
  B. the legacy CHECKPOINT (<ds>_224_baseline.pth) re-evaluated by the new code (shared/metrics.py and
     the cached-uint8 evaluation path) on the same legacy test data. A == B checks metrics + data path;
  C. a fresh retrain with the legacy recipe (config.TRAIN['cnn_legacy']: Adam 1e-3, constant LR,
     10 epochs, final epoch) through shared/train.py on the legacy data, evaluated the same way.
     A ~= C checks the training refactor. Bitwise equality is not expected (cuDNN nondeterminism and a
     different data-shuffling RNG stream), so C is judged against tolerances (--tol_auc, --tol_acc).

The retrained model is saved under models_v2_repro/ (never mixed with the real pipeline), where it can
also serve as the baseline for `CNN_pruning.py --legacy_kd` reproduction runs.
Report: results_v2_repro/legacy_repro_check_<ds>_s<seed>.json

    python tools/legacy_repro_check.py [--dataset bloodmnist] [--seed 42] [--skip_retrain]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared import artifacts, config, data, energy, metrics, models, train  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate(model, ds):
    di = data.info(ds)
    m = metrics.evaluate(model.to(DEVICE).eval(), data.iter_cached(ds, "test", config.EVAL_BATCH_SIZE, DEVICE),
                         di.task, di.num_classes, context=f"repro:{ds}", per_class=False).metrics
    # legacy 'acc' = top-1 (multiclass) / exact match (multilabel); legacy 'auc' = macro
    return {"loss": m["loss"], "acc": m["exact_match_acc"] if di.multi_label else m["accuracy"], "auc": m["auc_macro"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="bloodmnist", choices=config.DATASETS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip_retrain", action="store_true")
    ap.add_argument("--tol_auc", type=float, default=0.01)
    ap.add_argument("--tol_acc", type=float, default=0.02)
    a = ap.parse_args()
    ds = a.dataset
    config.enable_repro()
    config.DATASET_SOURCES[ds] = config.LEGACY_DATASET_SOURCES[ds]     # the data the legacy run used
    rep = {"dataset": ds, "seed": a.seed, "legacy_data": str(config.DATASET_SOURCES[ds][1])}

    summ = config.LEGACY_CNN_BASELINES / f"{ds}_224_summary.csv"
    if summ.exists():
        r = pd.read_csv(summ).iloc[0]
        rep["A_legacy_reported"] = {k: float(r[k]) for k in ("loss", "acc", "auc")}
    else:
        rep["A_legacy_reported"] = f"missing: {summ}"

    ck = config.LEGACY_CNN_BASELINES / f"{ds}_224_baseline.pth"
    if ck.exists():
        sd = torch.load(ck, map_location="cpu", weights_only=True)
        m = models.CustomResNet(models.infer_stage_planes(sd), num_classes=data.info(ds).num_classes)
        m.load_state_dict(sd)
        rep["B_legacy_checkpoint_new_eval"] = evaluate(m, ds)
    else:
        rep["B_legacy_checkpoint_new_eval"] = f"missing: {ck}"

    if not a.skip_retrain:
        energy.init_session()
        di = data.info(ds)
        mid = artifacts.make_model_id("resnet50", "baseline", "fp32", "torch_eager", a.seed)
        d = config.artifact_dir(ds, mid)
        if (d / artifacts.META).exists():
            print(f"reusing retrained model {d}")
            meta = artifacts.read_meta(d)
            model = models.build(meta["arch"]); model.load_state_dict(artifacts.load_state_dict(d / "weights.pt"))
        else:
            data.seed_everything(a.seed, deterministic=True)
            model, hist, info = train.fit(models.resnet50_imagenet(di.num_classes), ds, "cnn_legacy", a.seed, DEVICE,
                                          tag="repro_cnn_legacy")
            train.save_baseline(model, models.arch_resnet(di.num_classes), ds, "resnet50", a.seed, hist, info,
                                init="imagenet", results_subdir="baselines")
        rep["C_retrained_cnn_legacy"] = evaluate(model, ds)

    A, B, C = (rep.get(k) for k in ("A_legacy_reported", "B_legacy_checkpoint_new_eval", "C_retrained_cnn_legacy"))
    verdict = {}
    if isinstance(A, dict) and isinstance(B, dict):
        verdict["A_vs_B_metrics_and_data_path"] = {k: B[k] - A[k] for k in A}
        verdict["A_vs_B_match"] = abs(B["auc"] - A["auc"]) < 1e-4 and abs(B["acc"] - A["acc"]) < 1e-4
    if isinstance(A, dict) and isinstance(C, dict):
        verdict["A_vs_C_training"] = {k: C[k] - A[k] for k in A}
        verdict["A_vs_C_within_tolerance"] = abs(C["auc"] - A["auc"]) <= a.tol_auc and abs(C["acc"] - A["acc"]) <= a.tol_acc
    rep["verdict"] = verdict
    out = config.RESULTS_ROOT / f"legacy_repro_check_{ds}_s{a.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep, indent=2, default=str))
    print(f"report: {out}")


if __name__ == "__main__":
    main()
