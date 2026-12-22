"""One training loop for baselines, fine-tuning and distillation; resumable after every epoch. Also metrics and GPU energy."""
import math
import os
import time

import numpy as np
import pynvml
import torch
import torch.nn.functional as F
from scipy.stats import rankdata

from config import BATCH, BOOTSTRAPS, LR, MULTILABEL, PATIENCE, SEED
from data import DEV, arrays, batches

pynvml.nvmlInit()
GPU = pynvml.nvmlDeviceGetHandleByIndex(0)


def measure(fn):
    """Seconds and joules of fn(), above idle power."""
    if not hasattr(measure, "idle"):
        e = pynvml.nvmlDeviceGetTotalEnergyConsumption(GPU)
        time.sleep(10)
        measure.idle = (pynvml.nvmlDeviceGetTotalEnergyConsumption(GPU) - e) / 1e4
    t, e = time.time(), pynvml.nvmlDeviceGetTotalEnergyConsumption(GPU)
    fn()
    if DEV == "cuda":
        torch.cuda.synchronize()
    t = time.time() - t
    return t, (pynvml.nvmlDeviceGetTotalEnergyConsumption(GPU) - e) / 1e3 - measure.idle * t


def auc_acc(z, y):
    """Macro AUC (one-vs-rest) and accuracy (multi-label: mean over labels) from logits."""
    multi = y.ndim == 2
    acc = ((z > 0) == y).mean() if multi else (z.argmax(1) == y).mean()
    p = z if multi else torch.from_numpy(z).softmax(1).numpy()
    y = y if multi else np.eye(z.shape[1])[y]
    n1 = y.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        auc = ((rankdata(p, axis=0) * y).sum(0) - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
    return np.nanmean(auc), acc


def predict(net, ds, split, size=128):
    with torch.inference_mode():
        out = [(net(x).float().cpu(), y.cpu()) for x, y in batches(ds, split, size)]
    z, y = (torch.cat(v).numpy() for v in zip(*out))
    assert np.isfinite(z).all(), "model output is not finite"
    return z, y


def bootstrap(z, y):
    """AUC on resampled test sets; the same resamples for every model, so differences between models are paired."""
    g = np.random.default_rng(SEED)
    return np.array([auc_acc(z[i], y[i])[0] for i in (g.integers(0, len(y), len(y)) for _ in range(BOOTSTRAPS))])


def fit(net, ds, epochs, ckpt, teacher=None):
    """Train; return the state with the best validation AUC and the log."""
    net = net.to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
    steps = math.ceil(len(arrays(ds, "train")[0]) / BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, epochs=epochs, steps_per_epoch=steps, pct_start=0.06, cycle_momentum=False)
    scaler = torch.amp.GradScaler(DEV)
    parts, log, best = {"net": net, "opt": opt, "sched": sched, "scaler": scaler}, [], None
    if ckpt.exists():
        c = torch.load(ckpt, map_location=DEV, weights_only=False)
        log, best = c["log"], c["best"]
        for k, v in parts.items():
            v.load_state_dict(c[k])
    amp = torch.autocast(DEV, torch.float16)
    task = F.binary_cross_entropy_with_logits if ds == MULTILABEL else F.cross_entropy

    def epoch():
        net.train()
        for x, y in batches(ds, "train", BATCH, epoch=len(log)):
            with amp:
                z = net(x)
            loss = task(z.float(), y)
            if teacher:
                with torch.no_grad(), amp:
                    t = teacher(x)
                z, t = z.float() / 4, t.float() / 4  # temperature 4
                soft = F.binary_cross_entropy_with_logits(z, t.sigmoid()) if ds == MULTILABEL else \
                    F.kl_div(z.log_softmax(1), t.softmax(1), reduction="batchmean")
                loss = 0.5 * loss + 0.5 * 16 * soft
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

    while len(log) < epochs and len(log) - 1 - int(np.argmax([r["auc"] for r in log] or [0])) < PATIENCE:
        seconds, joules = measure(epoch)
        net.eval()
        with amp:
            auc = auc_acc(*predict(net, ds, "val"))[0]
        if best is None or auc > max(r["auc"] for r in log):
            best = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        log.append({"auc": float(auc), "seconds": seconds, "joules": joules})
        print(f"    epoch {len(log)}/{epochs}: val AUC {auc:.4f}, {seconds:.0f} s", flush=True)
        torch.save({"log": log, "best": best, **{k: v.state_dict() for k, v in parts.items()}}, f"{ckpt}.tmp")
        os.replace(f"{ckpt}.tmp", ckpt)
    return best, log
