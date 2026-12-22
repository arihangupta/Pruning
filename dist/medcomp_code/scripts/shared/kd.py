"""Knowledge-distillation loss shared by the CNN and ViT pipelines (one setting for both).

loss = (1 - alpha_distill) * task + alpha_distill * distill
    multiclass: distill = KL(softmax(t/T) || softmax(s/T)) * T^2,  task = CE
    multilabel: distill = BCE(sigmoid(s/T), sigmoid(t/T)) * T^2,   task = BCE   ('bce_soft')
                ('mse' = MSE on logits, the legacy ChestMNIST choice; legacy reproduction only)

settings() returns config.KD; settings(family, legacy=True) returns the old per-architecture
values (config.KD_LEGACY), which the pipelines allow only together with config.enable_repro().
The returned dict is stored verbatim in every KD model's meta.json under "kd".
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F

from . import config


def settings(family: str, legacy: bool = False) -> Dict[str, object]:
    s = dict(config.KD_LEGACY[family] if legacy else config.KD)
    s["settings"] = f"legacy_{family}" if legacy else "unified"
    return s


def distill_loss(s: torch.Tensor, t: torch.Tensor, multi_label: bool, T: float, multilabel_distill: str):
    s, t = s.float(), t.float()
    if not multi_label:
        return F.kl_div(F.log_softmax(s / T, 1), F.softmax(t / T, 1), reduction="batchmean") * T * T
    if multilabel_distill == "bce_soft":
        return F.binary_cross_entropy_with_logits(s / T, torch.sigmoid(t / T)) * T * T
    if multilabel_distill == "mse":
        return F.mse_loss(s, t)
    raise ValueError(multilabel_distill)


def kd_loss(s: torch.Tensor, t: torch.Tensor, y: torch.Tensor, multi_label: bool, kd: Dict[str, object]):
    a, T = float(kd["alpha_distill"]), float(kd["temperature"])
    task = F.binary_cross_entropy_with_logits(s.float(), y.float()) if multi_label else F.cross_entropy(s.float(), y)
    loss = (1 - a) * task + a * distill_loss(s, t, multi_label, T, kd["multilabel_distill"])
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite KD loss (batches are never silently skipped)")
    return loss
