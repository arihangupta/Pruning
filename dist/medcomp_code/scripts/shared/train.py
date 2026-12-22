"""Baseline fine-tuning shared by CNN_train.py and ViT_imgnet_train.py.

One loop for both architectures, so both use the same optimizer/scheduler/selection
(review Section 3.1). Recipes live in config.TRAIN.

* Checkpoint selection and early stopping use validation config.SELECTION_METRIC (macro AUC),
  computed by shared.metrics, never accuracy and never the test split.
* Each training epoch runs inside its own EnergyWindow (recorded as training_energy_J; this is
  not compression energy). Validation runs outside the windows.
* The deployable artifact is weights only; optimizer/scheduler state goes to _trainstate/.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config, data, energy, metrics, resume


def recipe(name: str, dataset: str) -> Dict[str, object]:
    r = dict(config.TRAIN[name])
    over = r.pop("multilabel_overrides", None)
    if over and dataset in config.MULTI_LABEL_DATASETS:
        r.update(over)
    r["name"] = name
    return r


def make_optimizer(model: nn.Module, r) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    if r["optimizer"] == "adamw":
        return torch.optim.AdamW(params, lr=r["lr"], weight_decay=r["weight_decay"])
    if r["optimizer"] == "adam":
        return torch.optim.Adam(params, lr=r["lr"], weight_decay=r["weight_decay"])
    raise ValueError(r["optimizer"])


def make_scheduler(opt, r, steps_per_epoch: int, epochs: int):
    total = max(1, epochs * steps_per_epoch)
    warm = int(r.get("warmup_epochs", 0)) * steps_per_epoch
    floor = r["min_lr"] / r["lr"]
    if r["scheduler"] == "constant":
        return torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    if r["scheduler"] == "warmup_cosine":
        def f(step):
            if step < warm:
                return (step + 1) / warm
            p = min(1.0, (step - warm) / max(1, total - warm))
            return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p))
        return torch.optim.lr_scheduler.LambdaLR(opt, f)
    raise ValueError(r["scheduler"])


def task_loss(out, y, multi_label: bool):
    return F.binary_cross_entropy_with_logits(out, y.float()) if multi_label else F.cross_entropy(out, y)


def validate(model, dataset: str, device, max_batches=None) -> Dict[str, float]:
    di = data.info(dataset)
    return metrics.evaluate(model, data.iter_cached(dataset, "val", config.EVAL_BATCH_SIZE, device,
                                                    max_batches=max_batches),
                            di.task, di.num_classes, context=f"{dataset}:val", per_class=False).metrics


def fit(model: nn.Module, dataset: str, recipe_name: str, seed: int, device,
        max_batches: Optional[int] = None, tag: str = "train",
        epoch_hook: Optional[Callable[[int, Dict[str, float]], None]] = None, resume_key: Optional[str] = None
        ) -> Tuple[nn.Module, List[Dict[str, object]], Dict[str, object]]:
    """Train `model` on `dataset`'s train split; returns (selected model, per-epoch history, info).

    info: recipe, selected_epoch, best val metric, training_energy_J/_raw, training_wall_s,
    'resumed_at', and 'trainstate' (optimizer/scheduler state dicts) for artifacts.save_trainstate.
    """
    r = recipe(recipe_name, dataset)
    di = data.info(dataset)
    data.seed_everything(seed, deterministic=True)
    loader = data.make_loader(dataset, "train", r["batch_size"], augment=r["augment"], shuffle=True,
                              seed=seed, num_workers=0 if max_batches else r["num_workers"])
    epochs = config.DRY_RUN_EPOCHS if max_batches else int(r["epochs"])
    steps = max_batches or len(loader)
    model = model.to(device)
    opt = make_optimizer(model, r)
    sched = make_scheduler(opt, r, steps, epochs)
    ledger = energy.CompressionLedger(f"{dataset}:{tag}")
    hist: List[Dict[str, object]] = []
    ckpt = resume.Checkpoint(dataset, resume_key, dict(recipe=r, seed=seed, epochs=epochs, steps=steps)) if resume_key else None

    def one_epoch(ep):
        model.train()
        tot, n = 0.0, 0
        for i, (x, y) in enumerate(data.limit_batches(loader, max_batches)):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            loss = task_loss(model(x), y, di.multi_label)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{dataset}:{tag} non-finite training loss at epoch {ep}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if r.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), r["grad_clip"])
            opt.step()
            sched.step()
            tot += loss.detach() * x.shape[0]   # no per-step host sync
            n += x.shape[0]
        return {"train_loss": float(tot / max(n, 1)), "lr": opt.param_groups[0]["lr"]}

    def one_val(ep):
        vm = validate(model, dataset, device, max_batches)          # outside the window
        if epoch_hook:
            epoch_hook(ep, vm)
        return vm

    sel = config.SELECTION_METRIC
    model, best_ep = resume.train_epochs(model, epochs=epochs, epoch_fn=one_epoch, val_fn=one_val, opt=opt, sched=sched,
                                         ledger=ledger, selection=None, tag=tag, log=hist, loader=loader, ckpt=ckpt,
                                         patience=r["early_stop_patience"], select=r["select"])   # 'last' = legacy save
    t = ledger.totals()
    info = {"train_recipe": r, "selected_epoch": best_ep, "epochs_run": len(hist),
            f"best_val_{sel}": hist[best_ep][f"val_{sel}"], "training_energy_J": t["energy_J"],
            "training_energy_J_raw": t["energy_J_raw"], "training_wall_s": t["wall_s"],
            "resumed_at": ckpt.resumed_at if ckpt else [],
            "trainstate": {"optimizer": opt.state_dict(), "lr_scheduler": sched.state_dict(),
                           "epoch": len(hist) - 1, "selected_epoch": best_ep}, "_ckpt": ckpt}
    return model, hist, info


def save_baseline(model: nn.Module, arch: dict, dataset: str, source_arch: str, seed: int,
                  hist: List[Dict[str, object]], info: Dict[str, object], init: str, results_subdir: str,
                  max_batches: Optional[int] = None, extra_meta: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    """Write the weights-only baseline artifact, its train state, the epoch history and one results row."""
    import pandas as pd
    from . import artifacts, backends
    meta = artifacts.new_meta(
        dataset=dataset, arch=arch, source_arch=source_arch, method_chain="baseline", precision="fp32",
        backend="torch_eager", seed=seed, source_model=None, init=init, provenance="v2",
        **{k: v for k, v in info.items() if k not in ("trainstate", "_ckpt")}, **(extra_meta or {}),
        **artifacts.measured_fields(model.cpu()))
    d = artifacts.save_torch_artifact(model.cpu(), meta)
    artifacts.save_trainstate(dataset, meta["model_id"], info["trainstate"])
    out = config.RESULTS_ROOT / results_subdir
    config.assert_new_output_path(out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(hist).assign(model_id=meta["model_id"]).to_csv(out / f"{dataset}_{meta['model_id']}_history.csv", index=False)
    row = backends.result_row(d, meta, max_batches, **{k: info[k] for k in
                                                       ("selected_epoch", "epochs_run", "training_energy_J")})
    artifacts.merge_csv(pd.DataFrame([row]), out / f"{dataset}_baselines.csv", ["model_id"])
    if info.get("_ckpt"):
        info["_ckpt"].clear()
    return meta


def ensure_baseline_row(dataset: str, model_id: str, max_batches: Optional[int] = None) -> None:
    """A run killed between saving the model and writing its results row: write the row, do not retrain."""
    import pandas as pd
    from . import artifacts, backends
    p = config.RESULTS_ROOT / "baselines" / f"{dataset}_baselines.csv"
    if p.exists() and model_id in set(pd.read_csv(p)["model_id"]):
        return
    d = config.artifact_dir(dataset, model_id)
    meta = artifacts.read_meta(d)
    p.parent.mkdir(parents=True, exist_ok=True)
    row = backends.result_row(d, meta, max_batches, **{k: meta.get(k) for k in ("selected_epoch", "epochs_run", "training_energy_J")})
    artifacts.merge_csv(pd.DataFrame([row]), p, ["model_id"])
