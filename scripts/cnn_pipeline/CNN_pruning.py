#!/usr/bin/env python3
"""CNN (ResNet-50) compression pipeline: structured pruning, pruning + KD, slim-student KD, the
extra-fine-tuning control, and reduced-precision variants of every result (shared/quantize.py).

Methods (chains in model ids; legacy names in config.LEGACY_METHOD_RENAME):
    pruning<r>      prune per stage (importance -> surgery -> local calibration) + global fine-tune
                    (formerly regional_pruning)
    pruning_kd<r>   as pruning, plus KD from the baseline before the global fine-tune (formerly hybrid_pruning)
    kd<r>           slim student (widths = baseline widths x (1-r)) trained by KD + fine-tune (formerly slim_kd)
                    student init: config.KD_STUDENT_INIT['cnn'] = 'imagenet_pruned' | 'random'
    baseline_ft     Section 3.2 control: the baseline fine-tuned for the same number of extra epochs
                    (config.EXTRA_FT), so compression effects are separated from extra training

Energy accounting: every compression compute step runs in its own shared.energy window (importance,
surgery, calibration, student init, each KD / fine-tune epoch, each precision conversion). Validation
passes for checkpoint selection run in separate windows; they are added to compression_energy_J by
default (config.COUNT_VALIDATION_IN_COMPRESSION_ENERGY) and always reported as
selection_eval_energy_J. Test evaluation, measurement and saving run outside every window.

KD uses the single setting config.KD (alpha_distill, T, multilabel loss; identical for the ViT
pipeline). --legacy_kd uses the old CNN values (config.KD_LEGACY) and writes to the *_repro roots.

Outputs:
    models_v2/<dataset>/<model_id>/{meta.json, weights.pt | model.ts | model.engine}
    results_v2/cnn_compression/<dataset>_compression_s<seed>.csv      one row per model (test metrics)
    results_v2/cnn_compression/<dataset>_stage_diagnostics_s<seed>.csv
    results_v2/cnn_compression/<dataset>_variant_status_s<seed>.csv   built/skipped/fallback per variant

    python CNN_pruning.py [--datasets ...] [--methods ...] [--ratios 0.3 0.5 0.7] [--seeds 42] [--dry_run]
"""
from __future__ import annotations

import argparse
import copy
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.optim as optim

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared import artifacts, backends, config, data, energy, kd, metrics, models, quantize, train  # noqa: E402
from shared.models import CustomResNet  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
STAGES = ["layer1", "layer2", "layer3", "layer4"]
EXPANSION = 4
METHODS = ["pruning", "pruning_kd", "kd", "baseline_ft"]
RATIO_METHODS = {"pruning", "pruning_kd", "kd"}
SOURCE_ARCH = "resnet50"

MAX_BATCHES = None                   # set to config.DRY_RUN_BATCHES by --dry_run
CALIB_N = None                       # smaller PTQ calibration set in --dry_run
VARIANTS_ONLY = None                 # --variants: subset of config.VARIANTS, e.g. fp16:torch_eager
KD_SETTINGS = kd.settings("cnn")     # --legacy_kd switches to config.KD_LEGACY['cnn']


def lim(it):
    return data.limit_batches(it, MAX_BATCHES)


# ---------------------------------------------------------------------------
# Channel grouping and importance
# ---------------------------------------------------------------------------
# Grouping: a bottleneck stage has `planes` internal channels p (conv1/conv2 outputs) and a residual
# stream of 4*planes expanded channels (conv3 / downsample outputs). This code couples them: keeping
# internal channel p keeps expanded channels {4p, 4p+1, 4p+2, 4p+3} in EVERY block of the stage
# (the residual stream must keep the same indices across blocks). Importance is therefore scored per
# p and aggregated over its expanded group.
def stage_orig_channels(model, stage_name):
    return next(getattr(model, stage_name).children()).conv1.out_channels


def _bn_buffers(model):
    return {k: v.detach().clone() for k, v in model.named_buffers()}


def compute_stage_keep(model: CustomResNet, stage_name: str, keep_k: int, loader, max_batches: int,
                       multi_label: bool):
    """Importance = activation norm x gradient norm x conv3 weight L1 per internal channel p
    (aggregated over {4p..4p+3}). The gradient comes from config.IMPORTANCE_LOSS:
    'task' = CE/BCE on the labels (default), 'activation' = legacy (act**2).mean().
    Runs in eval mode with gradients enabled, so BatchNorm running statistics are NOT updated (the
    legacy code ran in train mode and mutated them); buffers are also verified unchanged."""
    stage = getattr(model, stage_name)
    orig = stage_orig_channels(model, stage_name)
    act_norms = torch.zeros(orig, device=DEVICE)
    grad_norms = torch.zeros(orig, device=DEVICE)
    weight_l1 = torch.zeros(orig, device=DEVICE)
    with torch.no_grad():
        for block in stage.children():
            weight_l1 += block.conv3.weight.detach().abs().view(orig, EXPANSION, -1).sum(dim=(1, 2))
    saved = {}
    handle = stage.register_forward_hook(lambda m, i, o: saved.__setitem__("act", o))
    before = _bn_buffers(model)
    model.eval()
    n = 0
    try:
        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
            model.zero_grad(set_to_none=True)
            out = model(imgs)
            act = saved["act"]
            if config.IMPORTANCE_LOSS == "task":
                train.task_loss(out, labels, multi_label).backward()
            elif config.IMPORTANCE_LOSS == "activation":
                (act ** 2).mean().backward()
            else:
                raise ValueError(config.IMPORTANCE_LOSS)
            with torch.no_grad():
                a = act.detach().permute(1, 0, 2, 3).reshape(orig, EXPANSION, -1)
                act_norms += a.flatten(1).norm(dim=1)
                for block in stage.children():
                    g = block.conv3.weight.grad
                    if g is not None:
                        grad_norms += g.abs().view(g.shape[0], -1).norm(dim=1).view(orig, EXPANSION).norm(dim=1)
            n += 1
            if n >= max_batches:
                break
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
    after = _bn_buffers(model)
    assert all(torch.equal(before[k], after[k]) for k in before), "importance pass changed BN buffers"
    importance = (act_norms * grad_norms * weight_l1).cpu().numpy()
    keep = np.arange(orig) if keep_k >= orig else np.argsort(importance)[-keep_k:]
    return np.sort(keep)


def l1_stage_keep(model: CustomResNet, stage_name: str, keep_k: int):
    """Data-free L1-magnitude importance per internal channel p (conv1 + conv2 rows of p and conv3 rows
    of {4p..4p+3}, summed over the stage's blocks). Used for the 'imagenet_pruned' KD student init."""
    orig = stage_orig_channels(model, stage_name)
    score = torch.zeros(orig)
    with torch.no_grad():
        for b in getattr(model, stage_name).children():
            score += b.conv1.weight.detach().abs().flatten(1).sum(1).cpu()
            score += b.conv2.weight.detach().abs().flatten(1).sum(1).cpu()
            score += b.conv3.weight.detach().abs().view(orig, EXPANSION, -1).sum(dim=(1, 2)).cpu()
    keep = np.arange(orig) if keep_k >= orig else np.argsort(score.numpy())[-keep_k:]
    return np.sort(keep)


def build_pruned_copy(base: CustomResNet, keep: dict, num_classes: int) -> CustomResNet:
    """Copy weights of kept channels. For stage s with kept internal channels P, the residual
    stream keeps expanded rows {4p..4p+3 : p in P}, shared by every block of the stage."""
    planes = [len(keep[s]) for s in STAGES]
    new = CustomResNet(planes, num_classes=num_classes).to(DEVICE)
    with torch.no_grad():
        new.conv1.weight.copy_(base.conv1.weight)
        for a in ("weight", "bias", "running_mean", "running_var"):
            getattr(new.bn1, a).copy_(getattr(base.bn1, a))
        prev = torch.arange(64, device=DEVICE)

        def cp_bn(dst, src, idx):
            for a in ("weight", "bias", "running_mean", "running_var"):
                getattr(dst, a).copy_(getattr(src, a)[idx])

        for s in STAGES:
            kept = torch.as_tensor(keep[s], dtype=torch.long, device=DEVICE)
            exp = torch.cat([torch.arange(p * EXPANSION, (p + 1) * EXPANSION, device=DEVICE) for p in kept])
            for bi, (b0, b1) in enumerate(zip(getattr(base, s).children(), getattr(new, s).children())):
                in_idx = prev if bi == 0 else exp
                b1.conv1.weight.copy_(b0.conv1.weight[kept][:, in_idx]); cp_bn(b1.bn1, b0.bn1, kept)
                b1.conv2.weight.copy_(b0.conv2.weight[kept][:, kept]); cp_bn(b1.bn2, b0.bn2, kept)
                b1.conv3.weight.copy_(b0.conv3.weight[exp][:, kept]); cp_bn(b1.bn3, b0.bn3, exp)
                if b0.downsample is not None and b1.downsample is not None:
                    b1.downsample[0].weight.copy_(b0.downsample[0].weight[exp][:, in_idx])
                    cp_bn(b1.downsample[1], b0.downsample[1], exp)
            prev = exp
        new.fc.weight.copy_(base.fc.weight[:, prev])
        new.fc.bias.copy_(base.fc.bias)
    return new


# ---------------------------------------------------------------------------
# Training steps (each is called INSIDE an energy window; no evaluation/saving inside)
# ---------------------------------------------------------------------------
def calibrate_stage(model, stage_name, loader, multi_label):
    cfg = config.CNN_PRUNE
    for p in model.parameters():
        p.requires_grad = False
    for name, p in model.named_parameters():
        if name.startswith(stage_name):
            p.requires_grad = True
    opt = optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg["calib_lr"])
    model.train()
    steps = 0
    for _ in range(cfg["calib_epochs"]):
        for imgs, labels in lim(loader):
            opt.zero_grad(set_to_none=True)
            train.task_loss(model(imgs.to(DEVICE, non_blocking=True)), labels.to(DEVICE, non_blocking=True),
                            multi_label).backward()
            opt.step()
            steps += 1
            if steps >= cfg["calib_max_batches"]:
                break
    # Legacy bug fix: the old code never unfroze, so the later "global" fine-tune and KD only
    # updated the last calibrated stage (layer4). Everything is trainable again after calibration.
    for p in model.parameters():
        p.requires_grad = True
    return model


def assert_all_trainable(model, opt, where):
    """Guard against the legacy layer4-only bug: global stages must train the whole network."""
    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    in_opt = {id(p) for g in opt.param_groups for p in g["params"]}
    missing = [n for n, p in model.named_parameters() if id(p) not in in_opt]
    if frozen or missing:
        raise RuntimeError(f"{where}: {len(frozen)} frozen / {len(missing)} not-optimized parameters, "
                           f"e.g. {(frozen or missing)[:3]}")


def kd_epoch(student, teacher, loader, opt, multi_label):
    assert_all_trainable(student, opt, "kd_epoch")
    teacher.eval(); student.train()
    for b, (imgs, labels) in enumerate(lim(loader)):
        if config.CNN_KD["max_batches"] is not None and b >= config.CNN_KD["max_batches"]:
            break
        imgs, labels = imgs.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
        with torch.no_grad():
            t = teacher(imgs)
        loss = kd.kd_loss(student(imgs), t, labels, multi_label, KD_SETTINGS)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def finetune_epoch(model, loader, opt, multi_label):
    assert_all_trainable(model, opt, "finetune_epoch")
    model.train()
    for imgs, labels in lim(loader):
        opt.zero_grad(set_to_none=True)
        loss = train.task_loss(model(imgs.to(DEVICE, non_blocking=True)), labels.to(DEVICE, non_blocking=True), multi_label)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite fine-tune loss")
        loss.backward()
        opt.step()


# ---------------------------------------------------------------------------
# Selection (validation in its own windows)
# ---------------------------------------------------------------------------
def val_metrics(model, ds, selection_ledger, tag):
    di = data.info(ds)
    with selection_ledger.step(f"val_{tag}", codecarbon=False):
        res = metrics.evaluate(model, data.iter_cached(ds, "val", config.EVAL_BATCH_SIZE, DEVICE,
                                                       max_batches=MAX_BATCHES),
                               di.task, di.num_classes, context=f"{ds}:{tag}", per_class=False)
    return res.metrics


def trained_with_selection(model, ds, epochs, opt, step_fn, ledger, selection, tag, diag):
    """`epochs` epochs of `step_fn` (each in its own compression window); keep the epoch with the best
    validation macro AUC."""
    best, best_state, best_ep = -math.inf, None, -1
    for ep in range(epochs):
        with ledger.step(f"{tag}_ep{ep}"):
            step_fn(opt)
        vm = val_metrics(model, ds, selection, f"{tag}_ep{ep}")
        diag.append({"stage": f"{tag}_ep{ep}", **metrics.prefixed(vm, "val_")})
        if vm[config.SELECTION_METRIC] > best:
            best, best_ep = vm[config.SELECTION_METRIC], ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_ep


def extra_ft_epochs() -> int:
    e = config.EXTRA_FT["cnn"]["epochs"]
    return config.CNN_KD["epochs"] + config.CNN_PRUNE["finetune_epochs"] if e == "auto" else int(e)


# ---------------------------------------------------------------------------
# Pipelines
# ---------------------------------------------------------------------------
def run_prune(base, ds, ratio, train_loader, multi_label, ledger, selection, diag):
    model = copy.deepcopy(base).to(DEVICE)
    keep_ratio = 1.0 - ratio
    for s in STAGES:
        with ledger.step(f"prune_{s}"):
            orig = stage_orig_channels(model, s)
            keep_k = max(1, int(math.floor(orig * keep_ratio)))
            kept = compute_stage_keep(model, s, keep_k, lim(train_loader),
                                      MAX_BATCHES or config.CNN_PRUNE["importance_batches"], multi_label)
            keep = {k: (kept if k == s else np.arange(stage_orig_channels(model, k))) for k in STAGES}
            model = build_pruned_copy(model, keep, data.info(ds).num_classes)
            model = calibrate_stage(model, s, train_loader, multi_label)
        vm = val_metrics(model, ds, selection, f"after_{s}")
        diag.append({"stage": f"prune_{s}", "kept_channels": int(len(kept)), "orig_channels": int(orig),
                     **metrics.prefixed(vm, "val_")})
    return model


def make_student(baseline, ds, ratio, ledger):
    """Slim KD student. Width = baseline width x (1 - ratio) per stage."""
    init = config.KD_STUDENT_INIT["cnn"]
    nc = data.info(ds).num_classes
    planes = [max(1, int(p * (1.0 - ratio))) for p in models.infer_stage_planes(baseline.state_dict())]
    with ledger.step("student_init"):
        if init == "imagenet_pruned":
            keep = {s: l1_stage_keep(baseline, s, k) for s, k in zip(STAGES, planes)}
            student = build_pruned_copy(baseline, keep, nc)
        elif init == "random":
            student = CustomResNet(planes, num_classes=nc, random_init=True).to(DEVICE)
        else:
            raise ValueError(f"KD_STUDENT_INIT['cnn'] must be 'imagenet_pruned' or 'random', not {init!r}")
    return student, init


def run_method(method, baseline, base_meta, ds, ratio, train_loader, seed, rows, diag):
    di = data.info(ds)
    ml = di.multi_label
    chain = f"{method}{ratio:g}" if method in RATIO_METHODS else method
    if KD_SETTINGS["settings"] != "unified" and method in ("kd", "pruning_kd"):
        chain += "-legacykd"
    target = config.artifact_dir(ds, artifacts.make_model_id(SOURCE_ARCH, chain, "fp32", "torch_eager", seed))
    if (target / artifacts.META).exists():          # resume: never retrain or overwrite
        print(f"  exists, reusing {target.name}")
        rows.append(final_row(target, base_meta))
        return target
    ledger = energy.CompressionLedger(f"{ds}:{chain}")
    selection = energy.CompressionLedger(f"{ds}:{chain}:selection")
    mdiag, extra = [], {}

    if method in ("pruning", "pruning_kd"):
        model = run_prune(baseline, ds, ratio, train_loader, ml, ledger, selection, mdiag)
        extra.update(importance_loss=config.IMPORTANCE_LOSS, pruning_granularity="bottleneck_channel_group",
                     calibration=dict(epochs=config.CNN_PRUNE["calib_epochs"],
                                      max_batches=config.CNN_PRUNE["calib_max_batches"]))
    elif method == "kd":
        model, init = make_student(baseline, ds, ratio, ledger)
        extra.update(student_init=init, student_init_criterion="l1_magnitude" if init == "imagenet_pruned" else "")
    elif method == "baseline_ft":
        model = copy.deepcopy(baseline).to(DEVICE)
    else:
        raise ValueError(method)

    if method in ("pruning_kd", "kd"):
        opt = optim.Adam(model.parameters(), lr=config.CNN_KD["lr"])
        model, _ = trained_with_selection(model, ds, config.CNN_KD["epochs"], opt,
                                          lambda o: kd_epoch(model, baseline, train_loader, o, ml),
                                          ledger, selection, "kd", mdiag)
        extra["kd"] = {**KD_SETTINGS, "epochs": config.CNN_KD["epochs"], "lr": config.CNN_KD["lr"]}

    ft_epochs = extra_ft_epochs() if method == "baseline_ft" else config.CNN_PRUNE["finetune_epochs"]
    ft_lr = config.EXTRA_FT["cnn"]["lr"] if method == "baseline_ft" else config.CNN_PRUNE["finetune_lr"]
    opt = optim.Adam(model.parameters(), lr=ft_lr)
    model, best_ep = trained_with_selection(model, ds, ft_epochs, opt,
                                            lambda o: finetune_epoch(model, train_loader, o, ml),
                                            ledger, selection, "finetune", mdiag)
    extra.update(finetune=dict(epochs=ft_epochs, lr=ft_lr), selected_finetune_epoch=best_ep)

    # ---- outside all windows: measure, save, evaluate ----
    model = model.eval()
    legacy_names = {"pruning": "regional_pruning", "pruning_kd": "hybrid_pruning", "kd": "slim_kd"}
    meta = artifacts.new_meta(
        dataset=ds, arch=models.arch_resnet(di.num_classes, model.stage_planes), source_arch=SOURCE_ARCH,
        method_chain=chain, precision="fp32", backend="torch_eager", seed=seed,
        source_model=base_meta["model_id"], baseline_model=base_meta["model_id"],
        target_prune_ratio=ratio if method in RATIO_METHODS else None, legacy_method=legacy_names.get(method),
        **extra, **artifacts.measured_fields(model, base_meta["params"]))
    finish_meta(meta, method, ledger, selection)
    d = artifacts.save_torch_artifact(model.cpu(), meta)
    for r in mdiag:
        diag.append({"dataset": ds, "model_id": meta["model_id"], **r})
    rows.append(final_row(d, base_meta))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return d


def finish_meta(meta, method, ledger, selection):
    backends.add_step(meta, method, ledger)
    sel = selection.totals()
    meta["selection_eval_energy_J"] = sel["energy_J"]
    meta["selection_eval_energy_J_raw"] = sel["energy_J_raw"]
    meta["selection_eval_wall_s"] = sel["wall_s"]
    meta["selection_eval_counted"] = bool(config.COUNT_VALIDATION_IN_COMPRESSION_ENERGY)
    if config.COUNT_VALIDATION_IN_COMPRESSION_ENERGY:
        backends.add_step(meta, f"{method}_selection_eval", selection)


def final_row(artifact_dir, base_meta):
    return backends.result_row(artifact_dir, base_meta, max_batches=MAX_BATCHES)


def precision_variants(src_dir, base_meta, rows, status):
    dirs, st = quantize.make_variants(src_dir, only=VARIANTS_ONLY, calib_n=CALIB_N)
    status += st
    rows += [final_row(d, base_meta) for d in dirs]


def process_dataset(ds, seed, methods, ratios):
    print(f"\n===================== {ds.upper()} (seed {seed}) =====================")
    out_dir = config.RESULTS_ROOT / "cnn_compression"
    config.assert_new_output_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_dir = artifacts.find_baseline(ds, SOURCE_ARCH, seed)
    if base_dir is None:
        raise FileNotFoundError(f"No baseline for {ds} seed {seed} under {config.MODELS_ROOT}: run CNN_train.py first")
    base_meta = artifacts.read_meta(base_dir)
    baseline = backends.build_module(base_meta, artifacts.load_state_dict(base_dir / "weights.pt")).to(DEVICE).eval()
    print(f"Baseline: {base_dir}")

    data.seed_everything(seed, deterministic=True)
    bs = config.CNN_PRUNE["batch_sizes"].get(ds, 32)
    train_loader = data.make_loader(ds, "train", bs, augment="none", shuffle=True, seed=seed,
                                    num_workers=0 if MAX_BATCHES else 2)
    rows, diag, status = [final_row(base_dir, base_meta)], [], []
    precision_variants(base_dir, base_meta, rows, status)
    todo = [(m, None) for m in methods if m not in RATIO_METHODS] + \
           [(m, r) for r in ratios for m in methods if m in RATIO_METHODS]
    for method, ratio in todo:
        print(f"\n--- {method}" + (f" @ prune ratio {ratio}" if ratio is not None else "") + " ---")
        d = run_method(method, baseline, base_meta, ds, ratio, train_loader, seed, rows, diag)
        precision_variants(d, base_meta, rows, status)
    tag = f"_s{seed}"
    pd.DataFrame(rows).to_csv(out_dir / f"{ds}_compression{tag}.csv", index=False)
    pd.DataFrame(diag).to_csv(out_dir / f"{ds}_stage_diagnostics{tag}.csv", index=False)
    pd.DataFrame(status).to_csv(out_dir / f"{ds}_variant_status{tag}.csv", index=False)
    print(f"Saved {out_dir / f'{ds}_compression{tag}.csv'}")


def main():
    global MAX_BATCHES, CALIB_N, KD_SETTINGS, VARIANTS_ONLY
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=config.DATASETS)
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--ratios", nargs="+", type=float, default=config.PRUNE_RATIOS)
    ap.add_argument("--seeds", nargs="+", type=int, default=config.TRAIN_SEEDS)
    ap.add_argument("--variants", nargs="+", default=None,
                    help="build only these variants (default: all of config.VARIANTS), e.g. fp16:torch_eager int8:tensorrt")
    ap.add_argument("--legacy_kd", action="store_true",
                    help="LEGACY REPRODUCTION: old CNN KD values (config.KD_LEGACY['cnn']); outputs to *_repro roots")
    ap.add_argument("--dry_run", action="store_true", help="2 batches per loop; outputs to *_dryrun roots")
    args = ap.parse_args()
    VARIANTS_ONLY = args.variants
    if args.legacy_kd:
        KD_SETTINGS = kd.settings("cnn", legacy=True)
        config.enable_repro()
    if args.dry_run:
        MAX_BATCHES, CALIB_N = config.DRY_RUN_BATCHES, 64
        config.enable_dry_run()
    energy.init_session(dry_run=args.dry_run)
    print(f"Device {DEVICE}; KD settings {KD_SETTINGS}; backends: {backends.describe_available()}")
    failures = []
    for seed in args.seeds:
        for ds in args.datasets:
            try:
                process_dataset(ds, seed, args.methods, args.ratios)
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                failures.append((ds, seed, str(e)))
    if failures:
        print("FAILED:", failures)
        sys.exit(1)


if __name__ == "__main__":
    main()
