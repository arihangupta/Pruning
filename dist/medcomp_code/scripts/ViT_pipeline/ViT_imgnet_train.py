#!/usr/bin/env python3
"""timm ViT-Tiny/Small/Base baseline fine-tuning (ImageNet-pretrained) on MedMNIST.

Rewritten on top of shared/ (review Sections 2 and 3.1):
  * training loop = shared.train.fit (same as CNN_train.py); recipe config.TRAIN['vit']:
    AdamW lr 1e-4 / wd 0.005 (the legacy 'pretrained' strategy's values), warmup+cosine,
    early stopping and checkpoint selection on validation macro AUC (legacy: selected on
    AUC but early-stopped on accuracy for multiclass), legacy 'vit_standard' augmentation.
  * metrics from shared.metrics (the legacy weighted precision/recall/F1 are replaced).
  * weights-only artifact models_v2/<ds>/<vit_x>__baseline__fp32__torch_eager__s<seed>/; the
    optimizer/scheduler state that inflated the legacy .pth files goes to _trainstate/.
  * the unused from-scratch strategies (mixup, strong augmentation) are dropped; legacy
    new_baseline/ checkpoints are never touched.

    python ViT_imgnet_train.py [--datasets ...] [--archs ...] [--seeds ...] [--dry_run]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared import artifacts, config, data, energy, models, train  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run(ds: str, arch_name: str, seed: int, max_batches, pretrained: bool = True):
    short = arch_name.replace("_patch16_224", "")
    model_id = artifacts.make_model_id(short, "baseline", "fp32", "torch_eager", seed)
    if (config.artifact_dir(ds, model_id) / artifacts.META).exists():
        print(f"skip {ds} {short} s{seed}: exists")
        train.ensure_baseline_row(ds, model_id, max_batches)
        return
    print(f"\n=== {short} baseline: {ds} seed {seed} ===")
    di = data.info(ds)
    data.seed_everything(seed, deterministic=True)
    model, prov = models.create_timm_pretrained(arch_name, pretrained, di.num_classes, drop_path_rate=0.0)
    model, hist, info = train.fit(model, ds, config.VIT_TRAIN_RECIPE, seed, DEVICE, max_batches, tag="baseline", resume_key=model_id)
    train.save_baseline(model, models.arch_timm_vit(arch_name, di.num_classes), ds, short, seed, hist, info,
                        init="imagenet" if pretrained else "random", results_subdir="baselines",
                        max_batches=max_batches, extra_meta=prov)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=config.DATASETS)
    ap.add_argument("--archs", nargs="+", default=config.VIT_ARCHS, help="timm names or tiny/small/base")
    ap.add_argument("--seeds", nargs="+", type=int, default=config.TRAIN_SEEDS)
    ap.add_argument("--no_pretrained", action="store_true", help="random init (offline testing only)")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    max_batches = None
    if args.dry_run:
        max_batches = config.DRY_RUN_BATCHES
        config.enable_dry_run()
    args.archs = [models.resolve_vit_arch(x) for x in args.archs]   # accept 'small' or 'vit_small_patch16_224'
    energy.init_session(dry_run=args.dry_run)
    failures = []
    for seed in args.seeds:
        for ds in args.datasets:
            for a in args.archs:
                try:
                    run(ds, a, seed, max_batches, pretrained=not args.no_pretrained)
                except Exception as e:  # noqa: BLE001 - keep going, report at the end
                    import traceback
                    traceback.print_exc()
                    failures.append((ds, a, seed, repr(e)))
    if failures:
        print("FAILED:", failures)
        sys.exit(1)


if __name__ == "__main__":
    main()
