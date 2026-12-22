#!/usr/bin/env python3
"""ViT (timm ViT-Tiny/Small/Base) compression pipeline: one-shot structured pruning with recovery,
knowledge distillation into smaller ViTs, the extra-fine-tuning control, and reduced-precision
variants of every result (shared/quantize.py).

Methods (chains in model ids):
    pruning<r>        Taylor-scored gates on heads / MLP units / embedding dims: global ranking per
                      component, kept count per layer rounded to multiples of 32 (whole heads, >= 1), physically smaller DeployVisionTransformer, recovery epochs
    kd-<student>      student timm ViT (init config.KD_STUDENT_INIT['vit']) distilled from the teacher;
                      single KD setting config.KD shared with the CNN pipeline (alpha_distill, T,
                      multilabel loss). --legacy_kd = old ViT values, *_repro roots only.
    baseline_ft       Section 3.2 control (baseline + the pruning pipeline's recovery epoch budget)

Energy accounting: windows cover ONLY compression compute (importance + pruning + conversion; each
recovery / KD / control epoch; each precision conversion). Loading weights (incl. the timm download),
test evaluation, measurement and saving are outside every window. Validation passes for checkpoint
selection have their own windows; they are counted in compression_energy_J by default
(config.COUNT_VALIDATION_IN_COMPRESSION_ENERGY) and always reported as selection_eval_energy_J.

Outputs:
    models_v2/<dataset>/<model_id>/{meta.json, weights.pt | model.ts | model.engine}
    models_v2/<dataset>/_trainstate/<model_id>_trainstate.pth       optimizer/scheduler (KD)
    results_v2/vit_compression/<dataset>_{compression,diagnostics,variant_status}_s<seed>.csv

    python ViT_pruning.py [--datasets ...] [--archs ...] [--ratios 0.3 0.5 0.7] [--no_kd] [--dry_run]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from functools import partial
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared import artifacts, backends, config, data, energy, kd, metrics, models, quantize, resume  # noqa: E402
from shared.rounding import round_width  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VIT_CFG = {"vit_tiny_patch16_224": dict(embed_dim=192, depth=12, num_heads=3),
           "vit_small_patch16_224": dict(embed_dim=384, depth=12, num_heads=6),
           "vit_base_patch16_224": dict(embed_dim=768, depth=12, num_heads=12)}
if config.TINY_MODELS:
    for _c in VIT_CFG.values():
        _c["depth"] = 2
MAX_BATCHES = None                   # --dry_run
CALIB_N = None                       # smaller PTQ calibration set in --dry_run
VARIANTS_ONLY = None                 # --variants: subset of config.VARIANTS, e.g. fp16:torch_eager
FP32_ONLY = False                    # --fp32_only: variants are built later (run_all.py stage 8)
KD_SETTINGS = kd.settings("vit")     # --legacy_kd switches to config.KD_LEGACY['vit']


def lim(it):
    return data.limit_batches(it, MAX_BATCHES)


def short(timm_name: str) -> str:
    return timm_name.replace("_patch16_224", "")


# ---------------------------------------------------------------------------
# Gated ViT used only during pruning
# ---------------------------------------------------------------------------
class GateLayer(nn.Module):
    """Multiplicative gate on one structural dimension (heads, MLP hidden units or embedding dims)."""

    def __init__(self, n, view_shape):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n))
        self.view_shape = view_shape
        self.is_gate = True

    def forward(self, x):
        return x * self.weight.view(*self.view_shape)


class GatedMlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.hidden_gate = GateLayer(hidden, [1, 1, -1])
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.hidden_gate(self.fc1(x))))


class GatedAttention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.attn_gate = GateLayer(num_heads, [1, -1, 1, 1])

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        x = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1) @ v
        x = self.attn_gate(x).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class GatedBlock(nn.Module):
    def __init__(self, dim, num_heads, res_gate, drop_path):
        super().__init__()
        DropPath = models._timm_layers().DropPath
        norm = partial(nn.LayerNorm, eps=1e-6)
        self.norm1, self.attn = norm(dim), GatedAttention(dim, num_heads)
        self.norm2, self.mlp = norm(dim), GatedMlp(dim, dim * 4)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.res_gate = res_gate   # one gate shared by every block: prunes the embedding dimension

    def forward(self, x):
        x = self.res_gate(x + self.drop_path(self.attn(self.norm1(x))))
        return self.res_gate(x + self.drop_path(self.mlp(self.norm2(x))))


class GatedVisionTransformer(nn.Module):
    def __init__(self, num_classes, embed_dim, depth, num_heads, drop_path_rate=0.1):
        super().__init__()
        L = models._timm_layers()
        self.embed_dim, self.depth, self.num_heads = embed_dim, depth, num_heads
        self.patch_embed = L.PatchEmbed(img_size=config.IMG_SIZE, patch_size=16, in_chans=3, embed_dim=embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches + 1, embed_dim))
        self.res_gate = GateLayer(embed_dim, [1, 1, -1])
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([GatedBlock(embed_dim, num_heads, self.res_gate, dpr[i]) for i in range(depth)])
        # timm's final norm uses eps=1e-6; the legacy code used PyTorch's 1e-5 (kept only for legacy exports)
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        x = self.patch_embed(x)
        x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1) + self.pos_embed
        x = self.res_gate(x)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x)[:, 0])


def gated_from_baseline(timm_name, num_classes, baseline_sd) -> GatedVisionTransformer:
    """Gated model initialized from the fine-tuned baseline (no ImageNet download: every
    non-gate tensor is overwritten by the baseline anyway). Gates start at 1."""
    g = GatedVisionTransformer(num_classes, **VIT_CFG[timm_name])
    gsd = g.state_dict()
    n = 0
    for k, v in baseline_sd.items():
        if k in gsd and gsd[k].shape == v.shape:
            gsd[k].copy_(v)
            n += 1
    missing = [k for k in gsd if "gate" not in k and k not in baseline_sd]
    if missing:
        raise RuntimeError(f"baseline is missing tensors for the gated model: {missing[:5]}")
    g.load_state_dict(gsd)
    return g


# ---------------------------------------------------------------------------
# Importance (Taylor: (w * dL/dw)^2 on gate weights) and pruning
# ---------------------------------------------------------------------------
GATE_GROUPS = {"attn": "attn_gate", "mlp": "hidden_gate", "embed": "res_gate"}


def gate_modules(model):
    groups = {g: [] for g in GATE_GROUPS}
    for name, m in model.named_modules():      # named_modules de-duplicates the shared res_gate
        if isinstance(m, GateLayer):
            for g, key in GATE_GROUPS.items():
                if name.endswith(key):
                    groups[g].append(m)
    return groups


def collect_importance(model, loader, multi_label, max_batches):
    """Accumulate Taylor scores. Model in eval mode (no dropout/drop-path), weights not updated."""
    cfg = config.VIT_ONESHOT
    model.eval()
    groups = gate_modules(model)
    scores = {g: [torch.zeros_like(m.weight) for m in ms] for g, ms in groups.items()}
    loss_fn = nn.BCEWithLogitsLoss() if multi_label else nn.CrossEntropyLoss()
    steps = 0
    for images, labels in loader:
        for c in range(0, images.shape[0], cfg["importance_chunk"]):
            if steps >= max_batches:
                break
            x = images[c:c + cfg["importance_chunk"]].to(DEVICE, non_blocking=True)
            y = labels[c:c + cfg["importance_chunk"]].to(DEVICE, non_blocking=True)
            model.zero_grad(set_to_none=True)
            loss_fn(model(x), y.float() if multi_label else y).backward()
            with torch.no_grad():
                for g, ms in groups.items():
                    for i, m in enumerate(ms):
                        scores[g][i] += (m.weight * m.weight.grad).pow(2)
            steps += 1
        if steps >= max_batches:
            break
    model.zero_grad(set_to_none=True)
    return groups, {g: [s / max(steps, 1) for s in ss] for g, ss in scores.items()}


def rounding_multiples() -> dict:
    m = config.WIDTH_MULTIPLE["vit"]
    return {"embed": m, "mlp": m, "attn": None}      # None: whole heads, at least one per layer


def layer_keep_counts(flat, sizes, ratio, multiple):
    """Units kept per layer: rank ALL units of a component type globally, drop the floor(ratio * n) lowest, count
    the survivors of each layer, then round that count (whole heads: at least 1)."""
    k = int(len(flat) * ratio)
    keep = torch.ones_like(flat, dtype=torch.bool)
    keep[torch.argsort(flat, stable=True)[:k]] = False
    raw = [int(p.sum()) for p in keep.split(sizes)]
    return raw, [max(1, c) if multiple is None else round_width(c, n, multiple) for c, n in zip(raw, sizes)]


def prune_gates(groups, scores, ratio):
    """Zero the pruned gates. Global importance ranking -> rounded count per layer -> each layer keeps its
    highest-scoring units. Returns target/achieved numbers per component type."""
    out = {}
    with torch.no_grad():
        for g, ms in groups.items():
            sizes = [m.weight.numel() for m in ms]
            flat = torch.cat([s.flatten() for s in scores[g]])
            raw, counts = layer_keep_counts(flat, sizes, ratio, rounding_multiples()[g])
            for m, s, c in zip(ms, scores[g], counts):
                w = torch.zeros_like(m.weight)
                w[torch.argsort(s.flatten(), descending=True, stable=True)[:c]] = 1.0
                m.weight.copy_(w)
            out[g] = {"units": int(sum(sizes)), "pruned": int(sum(sizes) - sum(counts)), "kept_per_layer": counts,
                      "kept_per_layer_before_rounding": raw}
    return out


def achieved(pinfo):
    """Achieved unit ratios after rounding (per component type and over all units)."""
    names = {"attn": "heads", "mlp": "mlp_units", "embed": "embedding_dims"}
    return {"width_multiple": config.WIDTH_MULTIPLE["vit"],
            "achieved_unit_ratio": sum(p["pruned"] for p in pinfo.values()) / sum(p["units"] for p in pinfo.values()),
            "achieved_unit_ratios": {names[g]: p["pruned"] / p["units"] for g, p in pinfo.items()}}


def to_deploy(g: GatedVisionTransformer, num_classes):
    """Physically smaller DeployVisionTransformer (zero-gated units removed)."""
    thr = config.VIT_ONESHOT["gate_threshold"]
    res_mask = (g.res_gate.weight.abs() > thr).cpu()
    head_dim = g.embed_dim // g.num_heads
    head_masks = [(b.attn.attn_gate.weight.abs() > thr).cpu() for b in g.blocks]
    mlp_masks = [(b.mlp.hidden_gate.weight.abs() > thr).cpu() for b in g.blocks]
    arch = models.arch_deploy_vit(num_classes, int(res_mask.sum()), head_dim, g.depth,
                                  [int(m.sum()) for m in head_masks], [int(m.sum()) for m in mlp_masks],
                                  final_norm_eps=g.norm.eps)
    d = models.build(arch)
    gs = {k: v.detach().cpu() for k, v in g.state_dict().items()}
    ds = d.state_dict()
    # Gates are never trained (importance uses gradients only), so they are exactly 0 or 1 here.
    # Removing heads / MLP units is function-preserving. Removing embedding dims is NOT exact:
    # LayerNorm statistics in the gated model still include the zeroed dims; recovery fine-tuning
    # absorbs this (post_prune validation metrics are logged to the diagnostics CSV).
    for gl in [g.res_gate] + [b.attn.attn_gate for b in g.blocks] + [b.mlp.hidden_gate for b in g.blocks]:
        w = gl.weight.detach()
        if not torch.all((w == 0) | (w == 1)):
            raise RuntimeError("to_deploy expects binary (untrained) gates")
    with torch.no_grad():
        R = res_mask
        ds["patch_embed.proj.weight"].copy_(gs["patch_embed.proj.weight"][R])
        ds["patch_embed.proj.bias"].copy_(gs["patch_embed.proj.bias"][R])
        ds["pos_embed"].copy_(gs["pos_embed"][:, :, R])
        ds["cls_token"].copy_(gs["cls_token"][:, :, R])
        for i, (hm, mm) in enumerate(zip(head_masks, mlp_masks)):
            p = f"blocks.{i}."
            for n in ("norm1", "norm2"):
                ds[p + f"{n}.weight"].copy_(gs[p + f"{n}.weight"][R])
                ds[p + f"{n}.bias"].copy_(gs[p + f"{n}.bias"][R])
            heads = torch.where(hm)[0]
            if len(heads):
                rows = torch.cat([torch.arange(h * head_dim, (h + 1) * head_dim) for h in heads])
                qw, kw, vw = gs[p + "attn.qkv.weight"].chunk(3, 0)
                qb, kb, vb = gs[p + "attn.qkv.bias"].chunk(3, 0)
                ds[p + "attn.qkv.weight"].copy_(torch.cat([qw[rows][:, R], kw[rows][:, R], vw[rows][:, R]]))
                ds[p + "attn.qkv.bias"].copy_(torch.cat([qb[rows], kb[rows], vb[rows]]))
                ds[p + "attn.proj.weight"].copy_(gs[p + "attn.proj.weight"][R][:, rows])
            ds[p + "attn.proj.bias"].copy_(gs[p + "attn.proj.bias"][R])
            ds[p + "mlp.fc1.weight"].copy_(gs[p + "mlp.fc1.weight"][mm][:, R])
            ds[p + "mlp.fc1.bias"].copy_(gs[p + "mlp.fc1.bias"][mm])
            ds[p + "mlp.fc2.weight"].copy_(gs[p + "mlp.fc2.weight"][R][:, mm])
            ds[p + "mlp.fc2.bias"].copy_(gs[p + "mlp.fc2.bias"][R])
        ds["norm.weight"].copy_(gs["norm.weight"][R])
        ds["norm.bias"].copy_(gs["norm.bias"][R])
        ds["head.weight"].copy_(gs["head.weight"][:, R])
        ds["head.bias"].copy_(gs["head.bias"])
    d.load_state_dict(ds)
    return d.eval(), arch


# ---------------------------------------------------------------------------
# Training epochs (inside windows)
# ---------------------------------------------------------------------------
def recovery_epoch(model, loader, opt, sched, multi_label):
    model.train()
    for x, y in lim(loader):
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        out = model(x)
        loss = F.binary_cross_entropy_with_logits(out, y.float()) if multi_label else F.cross_entropy(out, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()


def kd_epoch(student, teacher, loader, opt, sched, multi_label):
    """shared.kd loss with the single config.KD setting (identical to the CNN pipeline)."""
    student.train(); teacher.eval()
    for x, y in lim(loader):
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        with torch.no_grad():
            t = teacher(x)
        loss = kd.kd_loss(student(x), t, y, multi_label, KD_SETTINGS)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        sched.step()


def warmup_cosine(opt, total_steps, warmup_steps, min_lr_ratio):
    def f(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(min_lr_ratio, 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))
    return optim.lr_scheduler.LambdaLR(opt, f)


def val_metrics(model, ds, selection, tag):
    di = data.info(ds)
    with selection.step(f"val_{tag}", codecarbon=False):
        r = metrics.evaluate(model, data.iter_cached(ds, "val", config.EVAL_BATCH_SIZE, DEVICE, max_batches=MAX_BATCHES),
                             di.task, di.num_classes, context=f"{ds}:{tag}", per_class=False)
    return r.metrics


def train_select(model, ds, epochs, epoch_fn, ledger, selection, tag, diag, opt, sched, loader, ckpt, patience=None):
    """One window per epoch; select on validation macro AUC (outside windows); early stop. Resumable."""
    return resume.train_epochs(model, epochs=epochs, epoch_fn=lambda ep: epoch_fn(),
                               val_fn=lambda ep: val_metrics(model, ds, selection, f"{tag}_ep{ep}"), opt=opt, sched=sched,
                               ledger=ledger, selection=selection, tag=tag, log=diag, loader=loader, ckpt=ckpt, patience=patience)


def fresh_start(ds, target, seed, **settings):
    """Same seed and a new loader for every model (results do not depend on what else ran in this process),
    plus the model's resume checkpoint."""
    data.seed_everything(seed, deterministic=True)
    loader = data.make_loader(ds, "train", config.VIT_ONESHOT["batch_size"], augment="vit_standard", shuffle=True, seed=seed,
                              num_workers=0 if MAX_BATCHES else 4)
    ckpt = resume.Checkpoint(ds, target.name, dict(settings, seed=seed, max_batches=MAX_BATCHES, epochs=config.DRY_RUN_EPOCHS if MAX_BATCHES else None))
    return loader, ckpt


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------
def run_pruning(arch_name, base_dir, base_meta, ds, ratio, seed, rows, diag):
    chain = f"pruning{ratio:g}"
    target = config.artifact_dir(ds, artifacts.make_model_id(short(arch_name), chain, "fp32", "torch_eager", seed))
    if (target / artifacts.META).exists():
        print(f"  exists, reusing {target.name}")
        rows.append(backends.result_row(target, base_meta, MAX_BATCHES))
        return target
    cfg, di = config.VIT_ONESHOT, data.info(ds)
    train_loader, ckpt = fresh_start(ds, target, seed, oneshot=cfg, ratio=ratio, width=config.WIDTH_MULTIPLE["vit"])
    ledger = energy.CompressionLedger(f"{ds}:{short(arch_name)}:{chain}")
    selection = energy.CompressionLedger(f"{ds}:{short(arch_name)}:{chain}:selection")
    mdiag = []
    st = ckpt.load("prune")
    if st is not None:           # pruning already done: rebuild the pruned model, do not rank again
        info = json.loads(st["info"])
        arch, pinfo, logs = info["arch"], info["pinfo"], json.loads(st["logs"])
        ledger.steps[:], selection.steps[:], mdiag[:] = logs["ledger"], logs["selection"], logs["log"]
        model = models.build(arch).to(DEVICE)
        model.load_state_dict(st["model"])
        resume.set_rng_state(st["rng"], train_loader)
        print("  [prune] already done, not repeated", flush=True)
    else:
        # ---- setup outside windows: weights already on disk, gated model built from them
        sd = artifacts.load_state_dict(base_dir / "weights.pt")
        gated = gated_from_baseline(arch_name, di.num_classes, sd).to(DEVICE)
        with ledger.step("importance_prune_convert"):
            groups, scores = collect_importance(gated, lim(train_loader), di.multi_label,
                                                MAX_BATCHES or cfg["importance_batches"])
            pinfo = prune_gates(groups, scores, ratio)
            model, arch = to_deploy(gated, di.num_classes)
            model = model.to(DEVICE)
        del gated
        vm = val_metrics(model, ds, selection, "post_prune")
        mdiag.append({"stage": "post_prune", **metrics.prefixed(vm, "val_")})
        ckpt.save("prune", {"model": resume._cpu(model.state_dict()), "info": json.dumps({"arch": arch, "pinfo": pinfo}),
                            "rng": resume.rng_state(train_loader),
                            "logs": resume.pack_logs(ledger=ledger.steps, selection=selection.steps, log=mdiag)})
        print(f"  [progress] pruned: {json.dumps(pinfo)}", flush=True)
    epochs = config.DRY_RUN_EPOCHS if MAX_BATCHES else cfg["recovery_epochs"]
    opt = optim.AdamW(model.parameters(), lr=cfg["recovery_lr"], weight_decay=cfg["weight_decay"])
    steps = epochs * (MAX_BATCHES or len(train_loader))
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=cfg["min_lr"])
    model, best_ep = train_select(model, ds, epochs,
                                  lambda: recovery_epoch(model, train_loader, opt, sched, di.multi_label),
                                  ledger, selection, "recovery", mdiag, opt, sched, train_loader, ckpt)
    # ---- outside windows: measure + save + evaluate
    meta = artifacts.new_meta(
        dataset=ds, arch=arch, source_arch=short(arch_name), method_chain=chain, precision="fp32",
        backend="torch_eager", seed=seed, source_model=base_meta["model_id"], baseline_model=base_meta["model_id"],
        target_prune_ratio=ratio, pruning_algorithm="vit_oneshot_taylor_gates", pruned_units=pinfo,
        selected_recovery_epoch=best_ep, resumed_at=ckpt.resumed_at, **achieved(pinfo), **artifacts.measured_fields(model.cpu(), base_meta["params"]))
    _finish(meta, ledger, selection, model, ds, mdiag, diag, rows, base_meta, ckpt)
    return config.artifact_dir(ds, meta["model_id"])


def run_kd(teacher_name, student_name, teacher_dir, teacher_meta, ds, seed, rows, diag):
    chain = f"kd-{short(student_name)}" + ("" if KD_SETTINGS["settings"] == "unified" else "-legacykd")
    target = config.artifact_dir(ds, artifacts.make_model_id(short(teacher_name), chain, "fp32", "torch_eager", seed))
    if (target / artifacts.META).exists():
        print(f"  exists, reusing {target.name}")
        rows.append(backends.result_row(target, teacher_meta, MAX_BATCHES))
        return target
    cfg, di = config.VIT_KD, data.info(ds)
    init = config.KD_STUDENT_INIT["vit"]
    if init not in ("imagenet", "random"):
        raise ValueError(f"KD_STUDENT_INIT['vit'] must be 'imagenet' or 'random', not {init!r}")
    train_loader, ckpt = fresh_start(ds, target, seed, vit_kd=cfg, kd=KD_SETTINGS, init=init)
    # ---- setup outside windows (pretrained download / weight loading)
    teacher = backends.build_module(teacher_meta, artifacts.load_state_dict(teacher_dir / "weights.pt")).to(DEVICE).eval()
    student, init_prov = models.create_timm_pretrained(student_name, init == "imagenet", di.num_classes)
    student = student.to(DEVICE)
    ledger = energy.CompressionLedger(f"{ds}:{chain}")
    selection = energy.CompressionLedger(f"{ds}:{chain}:selection")
    epochs = config.DRY_RUN_EPOCHS if MAX_BATCHES else cfg["epochs"]
    opt = optim.AdamW(student.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    nb = MAX_BATCHES or len(train_loader)
    sched = warmup_cosine(opt, epochs * nb, cfg["warmup_epochs"] * nb, cfg["min_lr"] / cfg["lr"])
    mdiag = []
    student, best_ep = train_select(student, ds, epochs,
                                    lambda: kd_epoch(student, teacher, train_loader, opt, sched, di.multi_label),
                                    ledger, selection, "kd", mdiag, opt, sched, train_loader, ckpt, patience=cfg["early_stop_patience"])
    del teacher
    meta = artifacts.new_meta(
        dataset=ds, arch=models.arch_timm_vit(student_name, di.num_classes), source_arch=short(teacher_name),
        method_chain=chain, precision="fp32", backend="torch_eager", seed=seed,
        source_model=teacher_meta["model_id"], baseline_model=teacher_meta["model_id"],
        teacher_model=teacher_meta["model_id"], student_init=init, student_init_weights=init_prov,
        student_baseline_model=artifacts.make_model_id(short(student_name), "baseline", "fp32", "torch_eager", seed),
        kd={**KD_SETTINGS, "epochs": epochs, "lr": cfg["lr"]},
        selected_epoch=best_ep, resumed_at=ckpt.resumed_at, **artifacts.measured_fields(student.cpu(), teacher_meta["params"]))
    artifacts.save_trainstate(ds, meta["model_id"], {"optimizer": opt.state_dict(), "lr_scheduler": sched.state_dict(),
                                                     "selected_epoch": best_ep})
    _finish(meta, ledger, selection, student, ds, mdiag, diag, rows, teacher_meta, ckpt)
    return config.artifact_dir(ds, meta["model_id"])


def run_extra_ft(arch_name, base_dir, base_meta, ds, seed, rows, diag):
    """Section 3.2 control: the baseline fine-tuned for the pruning pipeline's recovery budget."""
    chain = "baseline_ft"
    target = config.artifact_dir(ds, artifacts.make_model_id(short(arch_name), chain, "fp32", "torch_eager", seed))
    if (target / artifacts.META).exists():
        print(f"  exists, reusing {target.name}")
        rows.append(backends.result_row(target, base_meta, MAX_BATCHES))
        return target
    cfg, di = config.VIT_ONESHOT, data.info(ds)
    e = config.EXTRA_FT["vit"]["epochs"]
    n_ep = cfg["recovery_epochs"] if e == "auto" else int(e)
    epochs, lr = (config.DRY_RUN_EPOCHS if MAX_BATCHES else n_ep), config.EXTRA_FT["vit"]["lr"]
    train_loader, ckpt = fresh_start(ds, target, seed, oneshot=cfg, ft_epochs=n_ep, lr=lr)
    model = backends.build_module(base_meta, artifacts.load_state_dict(base_dir / "weights.pt")).to(DEVICE)
    ledger = energy.CompressionLedger(f"{ds}:{short(arch_name)}:{chain}")
    selection = energy.CompressionLedger(f"{ds}:{short(arch_name)}:{chain}:selection")
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg["weight_decay"])
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * (MAX_BATCHES or len(train_loader)),
                                                 eta_min=cfg["min_lr"])
    mdiag = []
    model, best_ep = train_select(model, ds, epochs,
                                  lambda: recovery_epoch(model, train_loader, opt, sched, di.multi_label),
                                  ledger, selection, "extra_ft", mdiag, opt, sched, train_loader, ckpt)
    meta = artifacts.new_meta(
        dataset=ds, arch=base_meta["arch"], source_arch=short(arch_name), method_chain=chain, precision="fp32",
        backend="torch_eager", seed=seed, source_model=base_meta["model_id"], baseline_model=base_meta["model_id"],
        finetune=dict(epochs=epochs, lr=lr), selected_finetune_epoch=best_ep, resumed_at=ckpt.resumed_at,
        **artifacts.measured_fields(model.cpu(), base_meta["params"]))
    _finish(meta, ledger, selection, model, ds, mdiag, diag, rows, base_meta, ckpt)
    return config.artifact_dir(ds, meta["model_id"])


def _finish(meta, ledger, selection, model, ds, mdiag, diag, rows, base_meta, ckpt):
    method = meta["method_chain"]
    backends.add_step(meta, method, ledger)
    sel = selection.totals()
    meta["selection_eval_energy_J"] = sel["energy_J"]
    meta["selection_eval_energy_J_raw"] = sel["energy_J_raw"]
    meta["selection_eval_wall_s"] = sel["wall_s"]
    meta["selection_eval_counted"] = bool(config.COUNT_VALIDATION_IN_COMPRESSION_ENERGY)
    if config.COUNT_VALIDATION_IN_COMPRESSION_ENERGY:
        backends.add_step(meta, f"{method}_selection_eval", selection)
    artifacts.save_torch_artifact(model.cpu(), meta)
    ckpt.clear()
    for r in mdiag:
        diag.append({"dataset": ds, "model_id": meta["model_id"], **r})
    rows.append(backends.result_row(config.artifact_dir(ds, meta["model_id"]), base_meta, MAX_BATCHES))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def precision_variants(src_dir, base_meta, rows, status):
    if FP32_ONLY:
        return
    dirs, st = quantize.make_variants(src_dir, only=VARIANTS_ONLY, calib_n=CALIB_N)
    status += st
    rows += [backends.result_row(d, base_meta, MAX_BATCHES) for d in dirs]


def process_dataset(ds, seed, archs, ratios, kd_pairs, extra_ft=True, pruning=True):
    print(f"\n===================== {ds.upper()} (seed {seed}) =====================")
    out = config.RESULTS_ROOT / "vit_compression"
    config.assert_new_output_path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, diag, bases, status = [], [], {}, []
    for a in sorted(set(archs) | {x for p in kd_pairs for x in p}):
        d = artifacts.find_baseline(ds, short(a), seed)
        if d is None:
            raise FileNotFoundError(f"no {short(a)} baseline for {ds} seed {seed} under {config.MODELS_ROOT}: "
                                    "run ViT_imgnet_train.py first")
        m = artifacts.read_meta(d); m["_dir"] = str(d)
        bases[a] = (d, m)
        if not FP32_ONLY:                    # ViT_imgnet_train.py already evaluated the baselines
            rows.append(backends.result_row(d, m, MAX_BATCHES))
        precision_variants(d, m, rows, status)
    for a in archs:
        if a not in bases:
            continue
        if extra_ft:
            print(f"\n--- baseline_ft {short(a)} ---")
            d = run_extra_ft(a, *bases[a], ds, seed, rows, diag)
            precision_variants(d, bases[a][1], rows, status)
        for ratio in ratios if pruning else []:
            print(f"\n--- pruning {short(a)} @ {ratio} ---")
            d = run_pruning(a, *bases[a], ds, ratio, seed, rows, diag)
            precision_variants(d, bases[a][1], rows, status)
    for t, s in kd_pairs:
        if t not in bases:
            continue
        print(f"\n--- KD {short(t)} -> {short(s)} ---")
        d = run_kd(t, s, *bases[t], ds, seed, rows, diag)
        precision_variants(d, bases[t][1], rows, status)
    artifacts.merge_csv(pd.DataFrame(rows), out / f"{ds}_compression_s{seed}.csv", ["model_id"])
    artifacts.merge_csv(pd.DataFrame(diag), out / f"{ds}_diagnostics_s{seed}.csv", ["model_id"])
    artifacts.merge_csv(pd.DataFrame(status), out / f"{ds}_variant_status_s{seed}.csv",
                        ["source_model", "precision", "requested_backend"])
    print(f"Saved {out / f'{ds}_compression_s{seed}.csv'}")


def main():
    global MAX_BATCHES, CALIB_N, KD_SETTINGS, VARIANTS_ONLY, FP32_ONLY
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=config.DATASETS)
    ap.add_argument("--archs", nargs="+", default=config.VIT_ARCHS, help="timm names or tiny/small/base; KD pairs "
                    "(config.VIT_KD_PAIRS) run only when teacher and student are both listed")
    ap.add_argument("--ratios", nargs="+", type=float, default=config.PRUNE_RATIOS)
    ap.add_argument("--seeds", nargs="+", type=int, default=config.TRAIN_SEEDS)
    ap.add_argument("--no_kd", action="store_true")
    ap.add_argument("--no_extra_ft", action="store_true", help="skip the baseline_ft control")
    ap.add_argument("--variants", nargs="+", default=None,
                    help="build only these variants (default: all of config.VARIANTS), e.g. fp16:torch_eager int8:tensorrt")
    ap.add_argument("--fp32_only", action="store_true", help="only the compressed fp32 models; variants are built later "
                    "by quantize.py (how run_all.py runs it)")
    ap.add_argument("--no_pruning", action="store_true")
    ap.add_argument("--kd_pairs", nargs="+", default=None, metavar="TEACHER:STUDENT",
                    help="only these pairs, e.g. small:tiny (default: every config pair with both archs listed)")
    ap.add_argument("--legacy_kd", action="store_true",
                    help="LEGACY REPRODUCTION: old ViT KD values (config.KD_LEGACY['vit']); outputs to *_repro roots")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    VARIANTS_ONLY, FP32_ONLY = args.variants, args.fp32_only
    if args.legacy_kd:
        KD_SETTINGS = kd.settings("vit", legacy=True)
        config.enable_repro()
    if args.dry_run:
        MAX_BATCHES, CALIB_N = config.DRY_RUN_BATCHES, 64
        config.enable_dry_run()
    energy.init_session(dry_run=args.dry_run)
    args.archs = [models.resolve_vit_arch(x) for x in args.archs]   # accept 'small' or 'vit_small_patch16_224'
    kd_pairs = [] if args.no_kd else [p for p in config.VIT_KD_PAIRS if p[0] in args.archs and p[1] in args.archs]
    if args.kd_pairs:
        want = [tuple(models.resolve_vit_arch(x) for x in p.split(":")) for p in args.kd_pairs]
        unknown = [p for p in want if p not in config.VIT_KD_PAIRS]
        if unknown:
            sys.exit(f"not in config.VIT_KD_PAIRS: {unknown}")
        kd_pairs = want
    failures = []
    for seed in args.seeds:
        for ds in args.datasets:
            try:
                process_dataset(ds, seed, args.archs, args.ratios, kd_pairs, extra_ft=not args.no_extra_ft,
                                pruning=not args.no_pruning)
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                failures.append((ds, seed, str(e)))
    if failures:
        print("FAILED:", failures)
        sys.exit(1)


if __name__ == "__main__":
    main()
