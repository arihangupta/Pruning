"""What precision did each layer REALLY end up in? (saved to every meta.json)

    layer_precision          {layer name: precision} for every conv / linear weight
    weight_pct_by_precision  % of conv + linear weight elements at each precision
    weight_bytes             computed from those layers, not from the requested precision

PyTorch backends are read from the tensors themselves. TensorRT is read from the engine inspector
(trt_layers / trt_module_precision); a weight layer the inspector does not list is 'unreported' and is
never assumed to be INT8.
"""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional

import torch
import torch.nn as nn

BYTES = {"fp32": 4.0, "fp16": 2.0, "bf16": 2.0, "int8": 1.0, "int4": 0.5}
_DT = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16", torch.int8: "int8", torch.qint8: "int8"}


class LayerSkippedError(RuntimeError):
    """An eligible layer was left unquantized."""


def weight_layers(model: nn.Module) -> Dict[str, nn.Module]:
    return {n: m for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))}


def pct(layer_prec: Dict[str, str], counts: Dict[str, int]) -> Dict[str, float]:
    tot = sum(counts[k] for k in layer_prec) or 1
    out: Dict[str, float] = {}
    for k, p in layer_prec.items():
        out[p] = out.get(p, 0.0) + 100.0 * counts[k] / tot
    return {k: round(v, 3) for k, v in sorted(out.items())}


# ---------------------------------------------------------------------------
# PyTorch modules (eager, torch_cpu INT8, torchao)
# ---------------------------------------------------------------------------
def tensor_precision(w) -> str:
    """Precision of a weight tensor, looking inside torchao tensor subclasses."""
    qmin, qmax = getattr(w, "quant_min", None), getattr(w, "quant_max", None)
    if hasattr(w, "tensor_impl"):
        rng = (int(qmax) - int(qmin)) if qmin is not None and qmax is not None else None
        if rng is not None and rng <= 15:
            return "int4"
        if rng is not None and rng <= 255:
            return "int8"
        d = w.tensor_impl.get_plain()[0]
        return {torch.int8: "int8", torch.uint8: "int8"}.get(d.dtype, str(d.dtype))
    name = type(w).__name__
    if name.startswith("Int4"):
        return "int4"
    if name.startswith("Int8"):
        return "int8"
    return _DT.get(w.dtype, str(w.dtype).replace("torch.", ""))


def module_precision(model: nn.Module) -> tuple:
    """({layer: precision}, {layer: element count}) for conv/linear layers, float or quantized."""
    prec, cnt = {}, {}
    for n, m in model.named_modules():
        w = getattr(m, "weight", None)
        if callable(w) and not isinstance(w, torch.Tensor):      # torch.ao quantized conv / linear
            try:
                w = w()
            except Exception:  # noqa: BLE001
                continue
            if not isinstance(w, torch.Tensor) or w.dim() < 2:
                continue
        elif not isinstance(m, (nn.Conv2d, nn.Linear)):
            continue
        prec[n], cnt[n] = tensor_precision(w), int(w.numel())
    return prec, cnt


def torch_report(model: nn.Module) -> Dict[str, object]:
    prec, cnt = module_precision(model)
    return {"layer_precision": prec, "weight_pct_by_precision": pct(prec, cnt), "precision_source": "module tensors"}


def _flat_bytes(t) -> int:
    if hasattr(t, "__tensor_flatten__") and type(t) not in (torch.Tensor, nn.Parameter):
        return sum(_flat_bytes(getattr(t, k)) for k in t.__tensor_flatten__()[0])
    return t.numel() * t.element_size()


def torchao_bytes(model: nn.Module) -> int:
    """Bytes of the tensors torchao actually stores (packed weights + scales + zero points)."""
    return int(sum(_flat_bytes(t.data if type(t) is nn.Parameter else t)
                   for t in list(model.parameters()) + list(model.buffers())))


def verify_all_linear(model: nn.Module, expected: str) -> None:
    """torchao skips a layer whose width does not fit the group size with only a log message.
    Raise instead, naming every nn.Linear that is not at the expected precision."""
    bad = {n: (tensor_precision(m.weight), tuple(m.weight.shape)) for n, m in model.named_modules()
           if isinstance(m, nn.Linear) and tensor_precision(m.weight) != expected}
    n_lin = sum(isinstance(m, nn.Linear) for m in model.modules())
    if n_lin == 0:
        raise LayerSkippedError("model has no nn.Linear layers to quantize")
    if bad:
        raise LayerSkippedError(f"{len(bad)}/{n_lin} linear layers were not quantized to {expected}: "
                                + ", ".join(f"{k} is {p} {s}" for k, (p, s) in list(bad.items())[:8]))


# ---------------------------------------------------------------------------
# TensorRT engine inspector
# ---------------------------------------------------------------------------
def _trt_type(s) -> Optional[str]:
    s = str(s or "").lower()
    if "int4" in s:
        return "int4"
    if "int8" in s:
        return "int8"
    if "bfloat16" in s or "bf16" in s:
        return "bf16"
    if "half" in s or "float16" in s or "fp16" in s:
        return "fp16"
    if "float" in s or "fp32" in s:
        return "fp32"
    return None


def trt_layers(inspector_json: str) -> List[dict]:
    """Compact per-layer rows from EngineInspector.get_engine_information(JSON)."""
    info = json.loads(inspector_json) if isinstance(inspector_json, str) else inspector_json
    rows = []
    for lay in info.get("Layers", []):
        if isinstance(lay, str):       # engine built without DETAILED verbosity
            rows.append({"name": lay})
            continue
        r = {"name": lay.get("Name", ""), "type": lay.get("LayerType"), "tactic": lay.get("TacticName"),
             "metadata": lay.get("Metadata", "")}
        w = lay.get("Weights")
        if isinstance(w, dict):
            r.update(weight_type=_trt_type(w.get("Type")), weight_count=int(w.get("Count", 0) or 0))
        for key, out in (("Inputs", "in_types"), ("Outputs", "out_types")):
            r[out] = [_trt_type(t.get("Format/Datatype") or t.get("Datatype")) for t in lay.get(key, []) if isinstance(t, dict)]
        rows.append(r)
    return rows


def onnx_scope(module_name: str) -> str:
    """'layer1.0.conv1' -> '/layer1/layer1.0/conv1' (how torch.onnx names the nodes of that module)."""
    out: List[str] = []
    for p in module_name.split("."):
        out.append(f"{out[-1]}.{p}" if p.isdigit() and out else p)
    return "/" + "/".join(out)


def trt_module_precision(model_fp32: nn.Module, layers: List[dict]) -> Dict[str, str]:
    """Precision of every conv/linear weight, matched to engine layers by ONNX node name. Weight type first;
    if the engine does not state it, the type of the layer's first input; otherwise 'unreported'."""
    out = {}
    for name in weight_layers(model_fp32):
        rx = re.compile(re.escape(onnx_scope(name)) + r"/(Conv|MatMul|Gemm)(?![A-Za-z])")
        found = None
        for r in layers:
            if not rx.search(r["name"] + " " + str(r.get("metadata", ""))):
                continue
            found = r.get("weight_type") or next((t for t in r.get("in_types", []) if t), None)
            if found:
                break
        out[name] = found or "unreported"
    return out


def trt_report(model_fp32: nn.Module, inspector_json: str, other_precision: str) -> Dict[str, object]:
    """`other_precision`: precision of everything that is not a conv/linear weight, also used (and
    flagged) for the bytes of weights the inspector does not report."""
    layers = trt_layers(inspector_json)
    mods = weight_layers(model_fp32)
    prec = trt_module_precision(model_fp32, layers)
    cnt = {n: int(m.weight.numel()) for n, m in mods.items()}
    p = pct(prec, cnt)
    total, wids = 0.0, {id(m.weight) for m in mods.values()}
    for n, m in mods.items():
        total += cnt[n] * BYTES[prec[n] if prec[n] in BYTES else other_precision]
        if prec[n] in ("int8", "int4"):
            total += 4 * m.weight.shape[0]              # one fp32 scale per output channel
    for t in list(model_fp32.parameters()):
        if id(t) not in wids:
            total += t.numel() * BYTES[other_precision]
    return {"layer_precision": prec, "weight_pct_by_precision": p, "precision_source": "TensorRT engine inspector",
            "weight_pct_unreported": p.get("unreported", 0.0), "weight_bytes": int(total),
            "weight_bytes_kind": "conv/linear weights at the precision reported by the engine inspector; "
                                 f"other tensors and unreported weights counted as {other_precision}",
            "trt_layers": [{k: v for k, v in r.items() if k in ("name", "type", "weight_type", "weight_count",
                                                                "in_types", "out_types")} for r in layers]}


# ---------------------------------------------------------------------------
# Simulated INT4 (accuracy only)
# ---------------------------------------------------------------------------
def simulate_int4_weights(model: nn.Module) -> nn.Module:
    """In place: symmetric per-output-channel INT4 fake quantization of every conv and linear weight. Weights
    stay fp32 tensors holding at most 16 distinct values per channel; activations are untouched."""
    with torch.no_grad():
        for m in weight_layers(model).values():
            w = m.weight
            s = w.abs().flatten(1).amax(1).clamp_min(1e-12) / 7.0
            s = s.view(-1, *([1] * (w.dim() - 1)))
            w.copy_(torch.clamp(torch.round(w / s), -8, 7) * s)
    return model
