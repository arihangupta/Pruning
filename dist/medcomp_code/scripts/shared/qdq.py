"""Explicit INT8 quantization for TensorRT: a copy of the model with quantize/dequantize (Q/DQ) nodes
on the input and the weight of EVERY conv and linear layer, exported to ONNX.

Why explicit: TensorRT's calibrator-based ("implicit") INT8 is deprecated since 10.x and opportunistic. It
uses INT8 only where that is faster and keeps layers near the output in floating point, so the final
linear layer may silently stay float. With Q/DQ nodes the model itself states what is INT8.

  weights      symmetric per output channel, max |w|
  activations  symmetric per tensor; range from the calibration images (config.CALIB['trt_calibrator']:
               'entropy' = KL divergence, 'percentile', 'minmax')
  ResNet       BatchNorm is folded into the convolutions first; the shortcut input of each residual addition
               is quantized too, so conv + add can fuse in INT8
  ViT          patch embedding + all nn.Linear; LayerNorm, softmax, GELU and attention products stay float
"""
from __future__ import annotations

import copy
import types
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config

N_BINS, N_LEVELS = 2048, 128


class ActQuant(nn.Module):
    """Identity while calibrating, then symmetric per-tensor INT8 fake quantization."""

    def __init__(self):
        super().__init__()
        self.mode, self.amax, self.hist = "max", 0.0, None
        self.register_buffer("scale", torch.tensor(1.0))

    def forward(self, x):
        if self.mode == "quant":
            return torch.fake_quantize_per_tensor_affine(x, float(self.scale), 0, -128, 127)
        a = x.detach().abs().float()
        if self.mode == "max":
            self.amax = max(self.amax, float(a.max()))
        elif self.amax > 0:
            h = torch.histc(a, bins=N_BINS, min=0.0, max=self.amax).double().cpu().numpy()
            self.hist = h if self.hist is None else self.hist + h
        return x


class QuantConv2d(nn.Module):
    def __init__(self, c: nn.Conv2d):
        super().__init__()
        self.conv_args = (c.stride, c.padding, c.dilation, c.groups)
        self.weight, self.bias = nn.Parameter(c.weight.detach().clone()), c.bias
        self.in_q = ActQuant()
        self.w_quant = _WeightQuant(self.weight)

    def forward(self, x):
        return F.conv2d(self.in_q(x), self.w_quant(self.weight, self.in_q.mode), self.bias, *self.conv_args)


class QuantLinear(nn.Module):
    def __init__(self, m: nn.Linear):
        super().__init__()
        self.weight, self.bias = nn.Parameter(m.weight.detach().clone()), m.bias
        self.in_q = ActQuant()
        self.w_quant = _WeightQuant(self.weight)

    def forward(self, x):
        return F.linear(self.in_q(x), self.w_quant(self.weight, self.in_q.mode), self.bias)


class _WeightQuant(nn.Module):
    def __init__(self, w):
        super().__init__()
        s = w.detach().abs().flatten(1).amax(1).clamp_min(1e-8) / 127.0
        self.register_buffer("scale", s)
        self.register_buffer("zero_point", torch.zeros(len(s), dtype=torch.int32, device=w.device))

    def forward(self, w, mode):
        if mode != "quant":
            return w
        return torch.fake_quantize_per_channel_affine(w, self.scale, self.zero_point, 0, -128, 127)


# ---------------------------------------------------------------------------
# Activation range
# ---------------------------------------------------------------------------
def entropy_threshold(hist: np.ndarray, amax: float, stride: int = 8) -> float:
    """|x| threshold whose 128-level quantization has the smallest KL divergence from the histogram."""
    hist = hist.astype(np.float64).copy()
    if hist.sum() <= 0:
        return amax
    hist[0] = hist[1]                       # exact zeros (ReLU, padding) must not dominate the fit
    if hist.sum() <= 0:
        return amax
    n, best = len(hist), (np.inf, len(hist))
    for i in range(N_LEVELS, n + 1, stride):
        p = hist[:i].copy()
        p[-1] += hist[i:].sum()             # clipped values land in the last bin
        nz = hist[:i] > 0
        idx = np.minimum((np.arange(i) * N_LEVELS) // i, N_LEVELS - 1)
        tot = np.bincount(idx, weights=hist[:i], minlength=N_LEVELS)
        cnt = np.bincount(idx, weights=nz.astype(float), minlength=N_LEVELS)
        q = np.where(nz, (tot / np.maximum(cnt, 1))[idx], 0.0)
        if q.sum() <= 0:
            continue
        p, q = p / p.sum(), q / q.sum()
        m = p > 0
        kl = float(np.sum(p[m] * np.log(p[m] / np.maximum(q[m], 1e-12))))
        if kl < best[0]:
            best = (kl, i)
    return amax * best[1] / n


def percentile_threshold(hist: np.ndarray, amax: float, q: float) -> float:
    c = np.cumsum(hist)
    return amax if c[-1] <= 0 else amax * (int(np.searchsorted(c, q * c[-1])) + 1) / len(hist)


# ---------------------------------------------------------------------------
# Model surgery
# ---------------------------------------------------------------------------
def fold_batchnorm(model: nn.Module) -> nn.Module:
    """conv + BatchNorm -> conv, for the module layouts of shared.models.CustomResNet."""
    from torch.nn.utils.fusion import fuse_conv_bn_eval
    for m in list(model.modules()):
        for i in (1, 2, 3):
            c, b = getattr(m, f"conv{i}", None), getattr(m, f"bn{i}", None)
            if isinstance(c, nn.Conv2d) and isinstance(b, nn.BatchNorm2d):
                setattr(m, f"conv{i}", fuse_conv_bn_eval(c, b))
                setattr(m, f"bn{i}", nn.Identity())
        d = getattr(m, "downsample", None)
        if isinstance(d, nn.Sequential) and len(d) == 2 and isinstance(d[1], nn.BatchNorm2d):
            d[0], d[1] = fuse_conv_bn_eval(d[0], d[1]), nn.Identity()
    return model


def _bottleneck_forward(self, x):
    out = self.relu(self.bn1(self.conv1(x)))
    out = self.relu(self.bn2(self.conv2(out)))
    out = self.bn3(self.conv3(out))
    identity = x if self.downsample is None else self.downsample(x)
    return self.relu(out + self.residual_q(identity))


def insert(model_fp32: nn.Module) -> nn.Module:
    from torchvision.models.resnet import Bottleneck
    m = fold_batchnorm(copy.deepcopy(model_fp32).float().eval())
    for mod in list(m.modules()):
        for name, child in list(mod.named_children()):
            if isinstance(child, nn.Conv2d):
                if child.padding_mode != "zeros" or isinstance(child.padding, str):
                    raise ValueError(f"unsupported conv padding in {name}")
                setattr(mod, name, QuantConv2d(child))
            elif isinstance(child, nn.Linear):
                setattr(mod, name, QuantLinear(child))
        if isinstance(mod, Bottleneck):
            mod.residual_q = ActQuant()
            mod.forward = types.MethodType(_bottleneck_forward, mod)
    dev = next(model_fp32.parameters()).device
    return m.to(dev).eval()


def calibrate(q: nn.Module, batches: List[torch.Tensor], method: str = None) -> Dict[str, object]:
    method = method or config.CALIB["trt_calibrator"]
    acts = {n: a for n, a in q.named_modules() if isinstance(a, ActQuant)}
    with torch.no_grad():
        for mode in ("max",) if method == "minmax" else ("max", "hist"):
            for a in acts.values():
                a.mode = mode
            for b in batches:
                q(b.float())
    unused = [n for n, a in acts.items() if a.amax <= 0]
    for a in acts.values():
        if method == "minmax" or a.amax <= 0:
            t = a.amax
        elif method == "entropy":
            t = entropy_threshold(a.hist, a.amax)
        elif method == "percentile":
            t = percentile_threshold(a.hist, a.amax, config.CALIB["trt_percentile"])
        else:
            raise ValueError(f"unknown calibrator {method!r}")
        a.scale.fill_(max(t, 1e-8) / 127.0)
        a.mode, a.hist = "quant", None
    return {"calibrator": method, "quant_style": "explicit Q/DQ", "n_activation_quantizers": len(acts),
            "all_zero_activations": unused, "calib_images": int(sum(len(b) for b in batches)),
            "percentile": config.CALIB["trt_percentile"] if method == "percentile" else None}
