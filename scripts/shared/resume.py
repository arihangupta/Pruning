"""Resumable epoch checkpoints for baseline training, KD, fine-tuning and pruning.

One folder per model being trained: MODELS_ROOT/<dataset>/_trainstate/resume/<model_id>/<phase>.pt, rewritten
atomically after every epoch with everything needed to continue as if nothing had happened: model,
optimizer, scheduler, epoch, best state, early-stop counter, RNG states (python, numpy, torch, CUDA, data
loader) and the energy windows measured so far. A phase that finished is marked done, so a run killed in
the fine-tune does not repeat its KD or pruning. The folder is removed once the final artifact is saved.

The work of an interrupted epoch is lost and repeated; its energy is not counted (meta.json lists the
epochs at which a run was resumed under 'resumed_at').

A checkpoint is only used if the settings it was made with are unchanged; otherwise it is moved aside
(never deleted) with a warning.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import shutil
import time
import warnings
from typing import Callable, Dict, List, Optional

import numpy as np
import torch

from . import artifacts, config


def _plain(o):
    return o.item() if hasattr(o, "item") else str(o)


def rng_state(loader=None) -> Dict[str, object]:
    n = np.random.get_state()
    out = {"python": random.getstate(), "numpy": [n[0], n[1].tolist(), int(n[2]), int(n[3]), float(n[4])],
           "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
    g = getattr(loader, "generator", None)
    out["loader"] = g.get_state() if g is not None else None
    return out


def set_rng_state(s: Dict[str, object], loader=None) -> None:
    v, st, g = s["python"]
    random.setstate((v, tuple(st), g))
    n = s["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(s["torch"].cpu())
    if s["cuda"] and torch.cuda.is_available() and len(s["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all([x.cpu() for x in s["cuda"]])
    if s.get("loader") is not None and getattr(loader, "generator", None) is not None:
        loader.generator.set_state(s["loader"].cpu())


class Checkpoint:
    def __init__(self, dataset: str, key: str, settings: Dict[str, object]):
        self.dir = config.MODELS_ROOT / dataset / "_trainstate" / "resume" / key
        config.assert_new_output_path(self.dir)
        self.fp = hashlib.sha1(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:16]
        self.resumed_at: List[str] = []
        self._checked = False

    def load(self, phase: str) -> Optional[Dict[str, object]]:
        p = self.dir / f"{phase}.pt"
        if not p.exists():
            return None
        try:
            d = torch.load(p, map_location="cpu", weights_only=True)
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"[resume] unreadable checkpoint {p} ({e}); this phase starts over")
            return None
        if d.get("fingerprint") != self.fp:
            aside = self.dir.with_name(f"{self.dir.name}.stale-{int(time.time())}")
            self.dir.rename(aside)
            warnings.warn(f"[resume] settings changed since {p} was written; moved to {aside} and starting over")
            return None
        self.resumed_at = list(d.get("resumed_at", []))
        return d

    def save(self, phase: str, payload: Dict[str, object]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        artifacts.atomic_torch_save({**payload, "fingerprint": self.fp, "resumed_at": self.resumed_at}, self.dir / f"{phase}.pt")

    def clear(self) -> None:
        """Remove this run's temporary checkpoints (call only after the final artifact exists)."""
        shutil.rmtree(self.dir, ignore_errors=True)


def pack_logs(**logs) -> str:
    return json.dumps(logs, default=_plain)


def _cpu(sd):
    return {k: v.detach().cpu().clone() for k, v in sd.items()}


def train_epochs(model, *, epochs: int, epoch_fn: Callable[[int], object], val_fn: Callable[[int], Dict[str, float]],
                 opt, sched, ledger, selection, tag: str, log: List[dict], loader, ckpt: Optional[Checkpoint],
                 patience: Optional[int] = None, select: str = "best"):
    """The one training loop: each epoch in its own energy window, selection on validation macro AUC, early
    stopping, and a checkpoint after every epoch. `log` gets one row per epoch. Returns (model, best epoch)."""
    sel = config.SELECTION_METRIC
    best, best_state, best_ep, bad, start = -math.inf, None, -1, 0, 0
    st = ckpt.load(tag) if ckpt else None
    if st is not None:
        logs = json.loads(st["logs"])
        ledger.steps[:] = logs["ledger"]
        if selection is not None:
            selection.steps[:] = logs["selection"]
        log[:] = logs["log"]
        best, best_ep, bad, best_state = st["best"], st["best_epoch"], st["bad"], st["best_state"]
        start = st["epoch"] + 1
        set_rng_state(st["rng"], loader)
        if st["done"]:
            print(f"  [{tag}] already finished (best epoch {best_ep}), not repeated", flush=True)
            model.load_state_dict(best_state)
            if opt is not None:
                opt.load_state_dict(st["opt"])
            return model, best_ep
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        if sched is not None:
            sched.load_state_dict(st["sched"])
        ckpt.resumed_at.append(f"{tag}:ep{start}")
        print(f"  [{tag}] resuming at epoch {start}/{epochs}", flush=True)
    for ep in range(start, epochs):
        t0 = time.time()
        with ledger.step(f"{tag}_ep{ep}"):
            extra = epoch_fn(ep) or {}
        vm = val_fn(ep)
        log.append({"stage": f"{tag}_ep{ep}", "epoch": ep, **{k: _plain(v) if hasattr(v, "item") else v for k, v in extra.items()},
                    **{f"val_{k}": v for k, v in vm.items()}, "epoch_energy_J": ledger.steps[-1]["energy_J"],
                    "epoch_wall_s": ledger.steps[-1]["wall_s"]})
        improved = vm[sel] > best
        best, bad = (vm[sel], 0) if improved else (best, bad + 1)
        if improved or select == "last" or best_state is None:
            best_ep, best_state = ep, _cpu(model.state_dict())
        done = ep + 1 >= epochs or bool(patience and bad >= patience)
        if ckpt:
            ckpt.save(tag, {"epoch": ep, "done": done, "model": _cpu(model.state_dict()), "best_state": best_state,
                            "opt": opt.state_dict(), "sched": sched.state_dict() if sched is not None else None,
                            "best": float(best), "best_epoch": best_ep, "bad": bad, "rng": rng_state(loader),
                            "logs": pack_logs(ledger=ledger.steps, selection=selection.steps if selection is not None else [], log=log)})
        print(f"  [progress] {tag} epoch {ep + 1}/{epochs} val {sel} {vm[sel]:.4f} best {best:.4f}@{best_ep} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if done:
            if ep + 1 < epochs:
                print(f"  [{tag}] early stop at epoch {ep}", flush=True)
            break
    if best_state is None:
        raise RuntimeError(f"{tag}: no epoch was run")
    model.load_state_dict(best_state)
    return model, best_ep
