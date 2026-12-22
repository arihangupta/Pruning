#!/usr/bin/env python3
"""ResNet-50 baseline fine-tuning on MedMNIST (bloodmnist, dermamnist, pathmnist, chestmnist).

Rewritten on top of shared/ (review Sections 2 and 3.1):
  * training loop = shared.train.fit, the same one ViT_imgnet_train.py uses. Default recipe
    config.TRAIN['cnn'] (AdamW, warmup+cosine, early stopping, best-validation checkpoint on val
    macro AUC). config.CNN_TRAIN_RECIPE='cnn_legacy' reproduces the old script (Adam 1e-3,
    10 epochs, final epoch saved; ChestMNIST 30 epochs with patience 5).
  * metrics from shared.metrics (macro OvR AUC primary, weighted AUC, top-1, macro F1;
    multilabel: macro AUC, per-label AUC, exact-match, Hamming, macro F1).
  * saved as a weights-only artifact models_v2/<ds>/resnet50__baseline__fp32__torch_eager__s<seed>/
    plus _trainstate/. Legacy CNN_exp1/ checkpoints are never touched.
  * one run per seed in config.TRAIN_SEEDS (or --seeds).

    python CNN_train.py [--datasets ...] [--seeds 42 43 44] [--recipe cnn|cnn_legacy] [--dry_run]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared import artifacts, config, data, energy, models, train  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run(ds: str, seed: int, recipe_name: str, max_batches):
    model_id = artifacts.make_model_id("resnet50", "baseline", "fp32", "torch_eager", seed)
    if (config.artifact_dir(ds, model_id) / artifacts.META).exists():
        print(f"skip {ds} s{seed}: {model_id} exists")
        train.ensure_baseline_row(ds, model_id, max_batches)
        return
    print(f"\n=== ResNet-50 baseline: {ds} seed {seed} recipe {recipe_name} ===")
    di = data.info(ds)
    data.seed_everything(seed, deterministic=True)
    model = models.resnet50_imagenet(di.num_classes)        # ImageNet download: outside any window
    model, hist, info = train.fit(model, ds, recipe_name, seed, DEVICE, max_batches, tag="baseline", resume_key=model_id)
    train.save_baseline(model, models.arch_resnet(di.num_classes, models.infer_stage_planes(model.state_dict())), ds, "resnet50", seed, hist, info,
                        init="imagenet", results_subdir="baselines", max_batches=max_batches)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=config.DATASETS)
    ap.add_argument("--seeds", nargs="+", type=int, default=config.TRAIN_SEEDS)
    ap.add_argument("--recipe", default=config.CNN_TRAIN_RECIPE, choices=["cnn", "cnn_legacy"])
    ap.add_argument("--dry_run", action="store_true", help=f"{config.DRY_RUN_BATCHES} batches, 1 epoch, *_dryrun roots")
    args = ap.parse_args()
    max_batches = None
    if args.dry_run:
        max_batches = config.DRY_RUN_BATCHES
        config.enable_dry_run()
    energy.init_session(dry_run=args.dry_run)
    for seed in args.seeds:
        for ds in args.datasets:
            run(ds, seed, args.recipe, max_batches)


if __name__ == "__main__":
    main()
