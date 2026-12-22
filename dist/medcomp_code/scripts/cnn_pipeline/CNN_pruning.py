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

    python CNN_pruning.py [--datasets ...] [--methods ...] [--ratios 0.3 0.5 0.7] [--seeds 42] [--fp32_only] [--dry_run]

Pruned widths are multiples of config.WIDTH_MULTIPLE['cnn'] (8). meta.json and the tables show the target
ratio, the achieved unit ratio and the achieved parameter reduction.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.optim as optim

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared import artifacts, backends, config, data, energy, kd, metrics, models, quantize, resume, train  # noqa: E402
from shared.rounding import pruned_width  # noqa: E402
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
FP32_ONLY = False                    # --fp32_only: variants are built later (run_all.py stage 8)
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


def kd_cfg() -> dict:
    return config.CNN_KD if KD_SETTINGS["settings"] == "unified" else config.CNN_KD_LEGACY


def long_training(model, epochs, lr, loader):
    """(optimizer, scheduler, patience) of the long phases, the same recipe as ViT KD. KD and the extra-training
    control share it, so the control really has the KD budget."""
    cfg = kd_cfg()
    if "warmup_epochs" not in cfg:
        return optim.Adam(model.parameters(), lr=lr), None, None
    nb = MAX_BATCHES or min(len(loader), cfg["max_batches"] or len(loader))
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg["weight_decay"])
    sched = train.make_scheduler(opt, dict(scheduler="warmup_cosine", warmup_epochs=cfg["warmup_epochs"], min_lr=cfg["min_lr"], lr=lr), nb, epochs)
    return opt, sched, cfg["early_stop_patience"]


def recovery_training(model, loader):
    """(epochs, lr, optimizer, scheduler) after plain pruning, the same recipe as ViT pruning recovery."""
    c = config.CNN_PRUNE
    if KD_SETTINGS["settings"] != "unified":                    # legacy reproduction: 2 epochs, Adam, constant lr
        return c["finetune_epochs"], c["finetune_lr"], optim.Adam(model.parameters(), lr=c["finetune_lr"]), None
    epochs, lr = config.DRY_RUN_EPOCHS if MAX_BATCHES else c["recovery_epochs"], c["recovery_lr"]
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=c["recovery_weight_decay"])
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * (MAX_BATCHES or len(loader)), eta_min=c["recovery_min_lr"])
    return epochs, lr, opt, sched


def kd_epoch(student, teacher, loader, opt, multi_label, sched=None):
    assert_all_trainable(student, opt, "kd_epoch")
    teacher.eval(); student.train()
    for b, (imgs, labels) in enumerate(lim(loader)):
        if kd_cfg()["max_batches"] is not None and b >= kd_cfg()["max_batches"]:
            break
        imgs, labels = imgs.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
        with torch.no_grad():
            t = teacher(imgs)
        loss = kd.kd_loss(student(imgs), t, labels, multi_label, KD_SETTINGS)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite KD loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if sched is not None:                       # the long recipe (long_training), as in ViT KD
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        if sched is not None:
            sched.step()


def finetune_epoch(model, loader, opt, multi_label, sched=None):
    assert_all_trainable(model, opt, "finetune_epoch")
    model.train()
    for imgs, labels in lim(loader):
        opt.zero_grad(set_to_none=True)
        loss = train.task_loss(model(imgs.to(DEVICE, non_blocking=True)), labels.to(DEVICE, non_blocking=True), multi_label)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite fine-tune loss")
        loss.backward()
        if sched is not None:                       # the long recipe (long_training), as in ViT KD
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if sched is not None:
            sched.step()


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


def trained_with_selection(model, ds, epochs, opt, step_fn, ledger, selection, tag, diag, loader, ckpt, sched=None, patience=None):
    """Up to `epochs` epochs of `step_fn` (each in its own compression window); keep the epoch with the best
    validation macro AUC. Resumable after every epoch."""
    return resume.train_epochs(model, epochs=epochs, epoch_fn=lambda ep: step_fn(opt),
                               val_fn=lambda ep: val_metrics(model, ds, selection, f"{tag}_ep{ep}"), opt=opt, sched=sched, patience=patience,
                               ledger=ledger, selection=selection, tag=tag, log=diag, loader=loader, ckpt=ckpt)


def extra_ft_epochs() -> int:
    e = config.EXTRA_FT["cnn"]["epochs"]
    return kd_cfg()["epochs"] + config.CNN_PRUNE["finetune_epochs"] if e == "auto" else int(e)


# ---------------------------------------------------------------------------
# Pipelines
# ---------------------------------------------------------------------------
def target_planes(planes, ratio):
    """Kept internal channels per stage: multiples of config.WIDTH_MULTIPLE['cnn']. The ONE rule used by
    pruning, pruning_kd and the KD student, so their widths always match."""
    return [pruned_width(p, ratio, config.WIDTH_MULTIPLE["cnn"]) for p in planes]


def run_prune(base, ds, ratio, train_loader, multi_label, ledger, selection, diag, ckpt):
    model, first = copy.deepcopy(base).to(DEVICE), 0
    planes = target_planes(base.stage_planes, ratio)
    st = ckpt.load("prune")
    if st is not None:
        logs = json.loads(st["logs"])
        ledger.steps[:], selection.steps[:], diag[:] = logs["ledger"], logs["selection"], logs["log"]
        model = CustomResNet([int(p) for p in st["planes"]], num_classes=data.info(ds).num_classes).to(DEVICE)
        model.load_state_dict(st["model"])
        resume.set_rng_state(st["rng"], train_loader)
        first = st["stage"] + 1
        if first < len(STAGES):
            ckpt.resumed_at.append(f"prune:{STAGES[first]}")
        print(f"  [prune] stages {STAGES[:first]} already done, not repeated", flush=True)
    for i, (s, keep_k) in enumerate(zip(STAGES, planes)):
        if i < first:
            continue
        with ledger.step(f"prune_{s}"):
            orig = stage_orig_channels(model, s)
            kept = compute_stage_keep(model, s, keep_k, lim(train_loader),
                                      MAX_BATCHES or config.CNN_PRUNE["importance_batches"], multi_label)
            keep = {k: (kept if k == s else np.arange(stage_orig_channels(model, k))) for k in STAGES}
            model = build_pruned_copy(model, keep, data.info(ds).num_classes)
            model = calibrate_stage(model, s, train_loader, multi_label)
        vm = val_metrics(model, ds, selection, f"after_{s}")
        diag.append({"stage": f"prune_{s}", "kept_channels": int(len(kept)), "orig_channels": int(orig),
                     **metrics.prefixed(vm, "val_")})
        ckpt.save("prune", {"stage": i, "planes": list(model.stage_planes), "model": resume._cpu(model.state_dict()),
                            "rng": resume.rng_state(train_loader),
                            "logs": resume.pack_logs(ledger=ledger.steps, selection=selection.steps, log=diag)})
        print(f"  [progress] pruning {s} ({i + 1}/{len(STAGES)}): {orig} -> {len(kept)} channels", flush=True)
    return model


def achieved(base_planes, planes, ratio):
    return {"width_multiple": config.WIDTH_MULTIPLE["cnn"],
            "achieved_unit_ratio": 1.0 - sum(planes) / sum(base_planes),
            "achieved_unit_ratios": {s: 1.0 - k / o for s, k, o in zip(STAGES, planes, base_planes)}}


def make_student(baseline, ds, ratio, ledger):
    """Slim KD student with exactly the widths pruning produces at this ratio."""
    init = config.KD_STUDENT_INIT["cnn"]
    nc = data.info(ds).num_classes
    planes = target_planes(models.infer_stage_planes(baseline.state_dict()), ratio)
    with ledger.step("student_init"):
        if init == "imagenet_pruned":
            keep = {s: l1_stage_keep(baseline, s, k) for s, k in zip(STAGES, planes)}
            student = build_pruned_copy(baseline, keep, nc)
        elif init == "random":
            student = CustomResNet(planes, num_classes=nc, random_init=True).to(DEVICE)
        else:
            raise ValueError(f"KD_STUDENT_INIT['cnn'] must be 'imagenet_pruned' or 'random', not {init!r}")
    return student, init


def run_method(method, baseline, base_meta, ds, ratio, seed, rows, diag):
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
    # every model starts from the same seed and its own loader: results do not depend on what else ran
    data.seed_everything(seed, deterministic=True)
    bs = config.CNN_PRUNE["batch_sizes"].get(ds, 32)
    train_loader = data.make_loader(ds, "train", bs, augment="none", shuffle=True, seed=seed,
                                    num_workers=0 if MAX_BATCHES else 2)
    ckpt = resume.Checkpoint(ds, target.name, dict(
        prune=config.CNN_PRUNE, cnn_kd=kd_cfg(), kd=KD_SETTINGS, ft=config.EXTRA_FT["cnn"], ratio=ratio, max_batches=MAX_BATCHES,
        width=config.WIDTH_MULTIPLE["cnn"], init=config.KD_STUDENT_INIT["cnn"], importance=config.IMPORTANCE_LOSS))
    ledger = energy.CompressionLedger(f"{ds}:{chain}")
    selection = energy.CompressionLedger(f"{ds}:{chain}:selection")
    mdiag, extra = [], {}

    if method in ("pruning", "pruning_kd"):
        model = run_prune(baseline, ds, ratio, train_loader, ml, ledger, selection, mdiag, ckpt)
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
        kd_epochs = config.DRY_RUN_EPOCHS if MAX_BATCHES else kd_cfg()["epochs"]
        opt, sched, patience = long_training(model, kd_epochs, kd_cfg()["lr"], train_loader)
        model, kd_best = trained_with_selection(model, ds, kd_epochs, opt,
                                                lambda o: kd_epoch(model, baseline, train_loader, o, ml, sched),
                                                ledger, selection, "kd", mdiag, train_loader, ckpt, sched, patience)
        extra["kd"] = {**KD_SETTINGS, "epochs": kd_epochs, "lr": kd_cfg()["lr"]}
        extra["selected_kd_epoch"] = kd_best

    ft_epochs = extra_ft_epochs() if method == "baseline_ft" else config.CNN_PRUNE["finetune_epochs"]
    ft_lr = config.EXTRA_FT["cnn"]["lr"] if method == "baseline_ft" else config.CNN_PRUNE["finetune_lr"]
    if method == "baseline_ft":
        ft_epochs = config.DRY_RUN_EPOCHS if MAX_BATCHES else ft_epochs
        opt, sched, patience = long_training(model, ft_epochs, ft_lr, train_loader)
    elif method == "pruning":
        ft_epochs, ft_lr, opt, sched = recovery_training(model, train_loader)
        patience = None
    else:
        opt, sched, patience = optim.Adam(model.parameters(), lr=ft_lr), None, None
    model, best_ep = trained_with_selection(model, ds, ft_epochs, opt,
                                            lambda o: finetune_epoch(model, train_loader, o, ml, sched),
                                            ledger, selection, "finetune", mdiag, train_loader, ckpt, sched, patience)
    extra.update(finetune=dict(epochs=ft_epochs, lr=ft_lr), selected_finetune_epoch=best_ep)

    if method in RATIO_METHODS:
        extra.update(achieved(baseline.stage_planes, model.stage_planes, ratio))
    extra["resumed_at"] = ckpt.resumed_at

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
    ckpt.clear()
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
    if FP32_ONLY:
        return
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

    rows, diag, status = [] if FP32_ONLY else [final_row(base_dir, base_meta)], [], []   # CNN_train.py already evaluated it
    precision_variants(base_dir, base_meta, rows, status)
    todo = [(m, None) for m in methods if m not in RATIO_METHODS] + \
           [(m, r) for r in ratios for m in methods if m in RATIO_METHODS]
    for method, ratio in todo:
        print(f"\n--- {method}" + (f" @ prune ratio {ratio}" if ratio is not None else "") + " ---")
        d = run_method(method, baseline, base_meta, ds, ratio, seed, rows, diag)
        precision_variants(d, base_meta, rows, status)
    tag = f"_s{seed}"
    artifacts.merge_csv(pd.DataFrame(rows), out_dir / f"{ds}_compression{tag}.csv", ["model_id"])
    artifacts.merge_csv(pd.DataFrame(diag), out_dir / f"{ds}_stage_diagnostics{tag}.csv", ["model_id"])
    artifacts.merge_csv(pd.DataFrame(status), out_dir / f"{ds}_variant_status{tag}.csv",
                        ["source_model", "precision", "requested_backend"])
    print(f"Saved {out_dir / f'{ds}_compression{tag}.csv'}")


def main():
    global MAX_BATCHES, CALIB_N, KD_SETTINGS, VARIANTS_ONLY, FP32_ONLY
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=config.DATASETS)
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--ratios", nargs="+", type=float, default=config.PRUNE_RATIOS)
    ap.add_argument("--seeds", nargs="+", type=int, default=config.TRAIN_SEEDS)
    ap.add_argument("--variants", nargs="+", default=None,
                    help="build only these variants (default: all of config.VARIANTS), e.g. fp16:torch_eager int8:tensorrt")
    ap.add_argument("--fp32_only", action="store_true", help="only the compressed fp32 model; precision/backend variants "
                    "are built later by quantize.py (how run_all.py runs it)")
    ap.add_argument("--legacy_kd", action="store_true",
                    help="LEGACY REPRODUCTION: old CNN KD values (config.KD_LEGACY['cnn']); outputs to *_repro roots")
    ap.add_argument("--dry_run", action="store_true", help="2 batches per loop; outputs to *_dryrun roots")
    args = ap.parse_args()
    VARIANTS_ONLY, FP32_ONLY = args.variants, args.fp32_only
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
