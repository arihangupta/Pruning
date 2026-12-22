"""Uniform model loading / building across backends and precisions.

    m = backends.load(artifact_dir)            # -> LoadedModel
    logits = m(x)                              # x: normalized float images; cast to m.input_dtype/m.device inside
    m.device, m.precision, m.backend_name, m.model_id, m.row_fields()

Backends and precisions (enum config.PRECISIONS, identical for CNN and ViT):

  torch_eager (GPU)   fp32       weights fp32, inputs fp32
                      fp16       weights + inputs cast to float16 (stored fp16)
                      amp_fp16   weights fp32, torch.autocast(float16); a RUNTIME mode of an fp32
                                 artifact: load(dir, precision="amp_fp16"). stored_dtype stays float32.
                      bf16       weights + inputs bfloat16 (stored bf16)
  tensorrt (GPU)      fp32/fp16/int8 engines built from an fp32 ONNX export with the TensorRT
                      Python API. INT8 = post-training calibration (entropy by default; minmax or
                      percentile via config.CALIB) on 512 TRAINING images. Engines are serialized.
                      Engines are specific to the GPU architecture + TensorRT version: build them on
                      the benchmarking machine.
  torch_cpu (CPU)     fp32: traced + frozen TorchScript.
                      int8 CNN: torch.ao FX graph-mode static PTQ (x86/fbgemm qconfig), same
                            512-image calibration set, traced + frozen.
                      int8 ViT: ONLY nn.Linear layers are quantized (static: each Linear wrapped in
                            QuantWrapper with per-tensor activation observers; falls back to dynamic
                            if static fails). LayerNorm, softmax, GELU and the patch-embedding conv stay
                            float. The mode actually used is written to meta.json.
  torchao_gpu         optional; int8 weight-only, int8 dynamic-activation, int4 weight-only on ViT
                      nn.Linear layers + torch.compile. Re-applied at load from the fp32 source.

Optional dependencies (tensorrt, torchao) fail gracefully: `available()` reports why, GPU INT8
falls back to torch_cpu INT8 with a warning, and every artifact/row records the backend actually
used plus `requested_backend` / `fallback_reason`.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from . import artifacts, config, models, precision as prec_mod

from .artifacts import base_chain  # noqa: E402  (single definition)

_DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16, "amp_fp16": torch.float32}


class BackendUnavailable(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Availability
# ---------------------------------------------------------------------------
def available() -> Dict[str, Dict[str, object]]:
    out = {"torch_eager": {"ok": torch.cuda.is_available(), "version": torch.__version__,
                           "reason": "" if torch.cuda.is_available() else "CUDA not available"},
           "torch_cpu": {"ok": True, "version": torch.__version__,
                         "quantized_engines": list(torch.backends.quantized.supported_engines)},
           "simulated": {"ok": True, "version": torch.__version__, "reason": "accuracy only"}}
    try:
        import tensorrt as trt
        out["tensorrt"] = {"ok": torch.cuda.is_available(), "version": trt.__version__,
                           "reason": "" if torch.cuda.is_available() else "CUDA not available"}
    except Exception as e:  # noqa: BLE001
        out["tensorrt"] = {"ok": False, "version": None, "reason": f"tensorrt not importable: {e}"}
    try:
        import torchao
        out["torchao_gpu"] = {"ok": torch.cuda.is_available(), "version": getattr(torchao, "__version__", "?"),
                              "reason": "" if torch.cuda.is_available() else "CUDA not available"}
    except Exception as e:  # noqa: BLE001
        out["torchao_gpu"] = {"ok": False, "version": None, "reason": f"torchao not importable: {e}"}
    return out


def _default_device(backend: str) -> torch.device:
    if backend == "torch_cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# LoadedModel
# ---------------------------------------------------------------------------
class LoadedModel:
    """Callable inference model with a uniform interface. Inference only."""

    training = False

    def __init__(self, fn: Callable, *, backend_name: str, precision: str, device, input_dtype,
                 meta: Dict[str, object], module: Optional[nn.Module] = None, autocast: bool = False,
                 compiled: Optional[str] = None):
        if precision not in config.PRECISIONS:
            raise ValueError(precision)
        self._fn, self.module, self.autocast = fn, module, autocast
        self.backend_name, self.precision = backend_name, precision
        self.device, self.input_dtype = torch.device(device), input_dtype
        self.meta, self.compiled = meta, compiled
        src = meta.get("source_arch", "?")
        self.model_id = meta["model_id"] if precision == meta.get("precision") else artifacts.make_model_id(
            src, meta["method_chain"], precision, backend_name, meta.get("seed", 0))

    def prepare(self, x: torch.Tensor) -> torch.Tensor:
        if x.device != self.device or x.dtype != self.input_dtype:
            x = x.to(self.device, self.input_dtype, non_blocking=True)
        return x

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = self.prepare(x)
        with torch.inference_mode():
            if self.autocast:
                with torch.autocast(device_type=self.device.type, dtype=torch.float16):
                    return self._fn(x)
            return self._fn(x)

    def eval(self):
        return self

    def train(self, mode=True):
        if mode:
            raise RuntimeError("LoadedModel is inference-only")
        return self

    def compile(self, mode: str = "max-autotune") -> "LoadedModel":
        """torch.compile variant (torch_eager only), reported as a separate 'compiled' mode."""
        if self.module is None or self.backend_name != "torch_eager":
            raise BackendUnavailable("compile() only applies to torch_eager models")
        cm = torch.compile(self.module, mode=mode)
        return LoadedModel(cm, backend_name=self.backend_name, precision=self.precision, device=self.device,
                           input_dtype=self.input_dtype, meta=self.meta, module=self.module,
                           autocast=self.autocast, compiled=mode)

    def row_fields(self) -> Dict[str, object]:
        m = self.meta
        return {"model_id": self.model_id, "dataset": m["dataset"], "source_arch": m.get("source_arch"),
                "method_chain": m.get("method_chain"), "base_chain": base_chain(m.get("method_chain", "")),
                "precision": self.precision, "backend": self.backend_name,
                "requested_backend": m.get("requested_backend", self.backend_name),
                "fallback_reason": m.get("fallback_reason", ""),
                "stored_dtype": m.get("stored_dtype"), "compiled": self.compiled or "",
                "device": str(self.device), "seed": m.get("seed"), "params": m.get("params"),
                "weight_bytes": m.get("weight_bytes"), "engine_bytes": m.get("engine_bytes"),
                "flops": m.get("flops"), "provenance": m.get("provenance", "v2"),
                "backend_version": m.get("backend_version", "")}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load(artifact_dir, precision: Optional[str] = None, device=None) -> LoadedModel:
    """Load any artifact. `precision` may only override fp32 -> amp_fp16 (a runtime mode)."""
    d = Path(artifact_dir)
    meta = artifacts.read_meta(d)
    meta["_dir"] = str(d)
    backend = meta["backend"]
    prec = precision or meta["precision"]
    if prec != meta["precision"] and not (backend == "torch_eager" and meta["precision"] == "fp32" and prec == "amp_fp16"):
        raise ValueError(f"{meta['model_id']}: cannot load stored {meta['precision']} as {prec}; build a "
                         f"{prec} artifact instead (sizes are always measured in the stored dtype)")
    # torch.compile'd torchao models need the "high" matmul setting torchao recommends; it is process-wide, so
    # every other backend resets it. Otherwise fp32 eager timings would depend on what was loaded before.
    torch.set_float32_matmul_precision("high" if backend == "torchao_gpu" else "highest")
    if backend == "torch_eager":
        return _load_eager(d, meta, prec, device)
    if backend == "simulated":
        return _load_simulated(d, meta, device)
    if backend == "torch_cpu":
        return _load_cpu(d, meta)
    if backend == "tensorrt":
        return _load_trt(d, meta, device)
    if backend == "torchao_gpu":
        return _load_torchao(d, meta, device)
    raise ValueError(f"unknown backend {backend!r}")


def build_module(meta: Dict[str, object], state_dict=None) -> nn.Module:
    m = models.build(meta["arch"])
    if state_dict is not None:
        m.load_state_dict(state_dict)
    return m.eval()


def _load_eager(d: Path, meta, prec: str, device) -> LoadedModel:
    device = torch.device(device) if device else _default_device("torch_eager")
    sd = artifacts.load_state_dict(d / meta["files"]["weights"])
    module = build_module(meta)
    module = module.to(_DTYPES[meta["precision"]])
    module.load_state_dict(sd)
    module = module.to(device).eval()
    if prec == "amp_fp16":
        module = module.float()
    in_dtype = _DTYPES[prec]
    return LoadedModel(module, backend_name="torch_eager", precision=prec, device=device, input_dtype=in_dtype,
                       meta=meta, module=module, autocast=(prec == "amp_fp16"))


def _load_simulated(d: Path, meta, device) -> LoadedModel:
    device = torch.device(device) if device else _default_device("torch_eager")
    module = build_module(meta, artifacts.load_state_dict(d / meta["files"]["weights"])).to(device).eval()
    return LoadedModel(module, backend_name="simulated", precision=meta["precision"], device=device,
                       input_dtype=torch.float32, meta=meta, module=module)


# ---------------------------------------------------------------------------
# torch_eager builders
# ---------------------------------------------------------------------------
def eager_cast(model_fp32: nn.Module, precision: str) -> nn.Module:
    """Copy of an fp32 module in the stored dtype for `precision` (fp32, fp16, bf16)."""
    if precision not in ("fp32", "fp16", "bf16"):
        raise ValueError(f"torch_eager artifacts are stored as fp32/fp16/bf16, not {precision}")
    return copy.deepcopy(model_fp32).eval().to(_DTYPES[precision])


def chain_with(method_chain: str, precision: str, suffix: str = "") -> str:
    base = base_chain(method_chain)
    return base if precision == "fp32" and not suffix else f"{base}+{precision}{suffix}"


def derived_meta(source_meta: Dict[str, object], precision: str, backend: str, suffix: str = "",
                 **extra) -> Dict[str, object]:
    """Meta for a variant of `source_meta` (an fp32 torch_eager artifact) at another precision/backend.
    Compression energy carries over from the source and the new step's energy is added by the caller."""
    keep = {k: v for k, v in source_meta.items() if not k.startswith("_")}
    chain = chain_with(source_meta["method_chain"], precision, suffix)
    m = artifacts.new_meta(dataset=keep["dataset"], arch=keep["arch"], source_arch=keep["source_arch"],
                           method_chain=chain, precision=precision, backend=backend, seed=keep["seed"],
                           source_model=keep["model_id"])
    for k in ("student_init", "target_prune_ratio", "achieved_unit_ratio", "achieved_unit_ratios", "width_multiple", "params", "flops", "flops_tool", "param_reduction_pct", "baseline_model",
              "teacher_model", "student_baseline_model", "kd", "pruning_algorithm"):
        if k in keep:
            m[k] = keep[k]
    m["source_provenance"] = keep.get("provenance", "v2")
    m["compression_steps"] = list(keep.get("compression_steps", []))
    m["compression_energy_J"] = float(keep.get("compression_energy_J", 0.0))
    m["compression_energy_J_raw"] = float(keep.get("compression_energy_J_raw", 0.0))
    m["compression_wall_s"] = float(keep.get("compression_wall_s", 0.0))
    m["source_dir"] = source_meta.get("_dir")
    m.update(extra)
    return m


def add_step(meta: Dict[str, object], step_name: str, ledger) -> Dict[str, object]:
    """Append a CompressionLedger's totals as one chain step and update the chain totals."""
    t = ledger.totals()
    meta["compression_steps"] = list(meta.get("compression_steps", [])) + [
        {"step": step_name, "energy_J": t["energy_J"], "energy_J_raw": t["energy_J_raw"], "wall_s": t["wall_s"],
         "cpu_energy_J": t["cpu_energy_J"], "cc_energy_kWh": t["cc_energy_kWh"], "n_windows": t["n_windows"],
         "any_throttled": t["any_throttled"], "gpu_energy_method": t["gpu_energy_method"],
         "windows": [{"window": w["window"], "energy_J": w["energy_J"], "energy_J_raw": w["energy_J_raw"],
                      "wall_s": w["wall_s"], "domain": w.get("energy_domain", "gpu"),
                      "throttled": bool(w.get("throttled")), "cc_status": w.get("cc_status")}
                     for w in ledger.steps]}]
    meta["compression_energy_J"] = float(meta.get("compression_energy_J", 0.0)) + t["energy_J"]
    meta["compression_energy_J_raw"] = float(meta.get("compression_energy_J_raw", 0.0)) + t["energy_J_raw"]
    meta["compression_wall_s"] = float(meta.get("compression_wall_s", 0.0)) + t["wall_s"]
    return meta


# ---------------------------------------------------------------------------
# torch_cpu
# ---------------------------------------------------------------------------
def _cpu_engine() -> str:
    pref = config.CALIB["cpu_engine"]
    eng = list(torch.backends.quantized.supported_engines)
    for e in (pref, "x86", "fbgemm", "qnnpack"):
        if e in eng:
            return e
    raise BackendUnavailable(f"no quantized engine available (supported: {eng})")


def _trace_freeze(m: nn.Module, example: torch.Tensor):
    with torch.inference_mode(False), torch.no_grad():
        ts = torch.jit.trace(m, example, check_trace=False)
        try:
            ts = torch.jit.freeze(ts.eval())
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"[backends] torch.jit.freeze failed ({e}); saving unfrozen TorchScript")
    return ts


def quantize_cpu_int8(model_fp32: nn.Module, family: str, calib_batches: List[torch.Tensor]):
    """Returns (quantized float-in/float-out module on CPU, info dict). Calibration batches must come
    from the TRAINING split (data.calibration_batches)."""
    engine = _cpu_engine()
    torch.backends.quantized.engine = engine
    m = copy.deepcopy(model_fp32).cpu().float().eval()
    calib = [b.detach().cpu().float() for b in calib_batches]
    info = {"cpu_quant_engine": engine, "calib_images": int(sum(len(b) for b in calib))}
    with torch.no_grad():
        if family == "resnet":
            from torch.ao.quantization import get_default_qconfig_mapping
            from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
            prepared = prepare_fx(m, get_default_qconfig_mapping(engine), example_inputs=(calib[0][:1],))
            for b in calib:
                prepared(b)
            q = convert_fx(prepared)
            info.update(quant_mode="fx_static_ptq", quantized_layers="all conv/linear/add (FX default qconfig mapping)")
            return q, info
        # ViT: nn.Linear only. LayerNorm, softmax, GELU, patch-embed conv stay float.
        mode = config.VIT_CPU_INT8_MODE
        if mode == "static":
            try:
                q = _vit_linear_static(m, calib, engine)
                info.update(quant_mode="linear_only_static_ptq",
                            quantized_layers="nn.Linear (qkv, proj, fc1, fc2, head); LayerNorm/softmax/GELU/patch-embed float")
                return q, info
            except Exception as e:  # noqa: BLE001
                warnings.warn(f"[backends] static Linear PTQ failed for ViT ({e}); falling back to dynamic")
                info["static_failure"] = str(e)
        from torch.ao.quantization import quantize_dynamic
        q = quantize_dynamic(m, {nn.Linear}, dtype=torch.qint8)
        info.update(quant_mode="linear_only_dynamic",
                    quantized_layers="nn.Linear weights int8, activations quantized dynamically per batch; "
                                     "LayerNorm/softmax/GELU/patch-embed float")
        return q, info


def _vit_linear_static(m: nn.Module, calib, engine: str) -> nn.Module:
    from torch.ao.quantization import QuantWrapper, convert, get_default_qconfig, prepare
    qconfig = get_default_qconfig(engine)
    wrapped = 0

    def swap(parent):
        nonlocal wrapped
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear):
                w = QuantWrapper(child)
                w.qconfig = qconfig
                setattr(parent, name, w)
                wrapped += 1
            else:
                swap(child)
    m.qconfig = None
    swap(m)
    if wrapped == 0:
        raise RuntimeError("no nn.Linear layers found")
    prepare(m, inplace=True)
    for b in calib:
        m(b)
    convert(m, inplace=True)
    return m


def save_cpu_artifact(module_cpu: nn.Module, ts, meta: Dict[str, object], overwrite: bool = False) -> Path:
    """TorchScript (traced + frozen, produced by _trace_freeze) artifact for torch_cpu fp32 or int8."""
    d = artifacts.prepare_dir(config.artifact_dir(meta["dataset"], meta["model_id"]), overwrite)
    ts.save(str(d / "model.ts.tmp"))
    (d / "model.ts.tmp").replace(d / "model.ts")
    meta = dict(meta)
    meta["weight_bytes"] = artifacts.weight_bytes(module_cpu.state_dict())
    meta.update(prec_mod.torch_report(module_cpu))
    meta["file_bytes"] = (d / "model.ts").stat().st_size
    meta["files"] = {"torchscript": "model.ts"}
    meta["backend_version"] = f"torch {torch.__version__} / quantized engine {torch.backends.quantized.engine}"
    artifacts.write_meta(d, meta)
    return d


def _load_cpu(d: Path, meta) -> LoadedModel:
    if meta["precision"] == "int8":
        torch.backends.quantized.engine = meta.get("cpu_quant_engine", _cpu_engine())
    ts = torch.jit.load(str(d / meta["files"]["torchscript"]), map_location="cpu").eval()
    return LoadedModel(ts, backend_name="torch_cpu", precision=meta["precision"], device="cpu",
                       input_dtype=torch.float32, meta=meta)


# ---------------------------------------------------------------------------
# TensorRT (ONNX -> TensorRT Python API)
# ---------------------------------------------------------------------------
def _trt():
    try:
        import tensorrt as trt
        return trt
    except Exception as e:  # noqa: BLE001
        raise BackendUnavailable(f"tensorrt not importable: {e}") from e


def export_onnx(model_fp32: nn.Module) -> bytes:
    """fp32 ONNX export (dynamic batch) returned as bytes, so nothing is written inside energy windows."""
    import inspect
    m = copy.deepcopy(model_fp32).cpu().float().eval()
    x = torch.randn(1, 3, config.IMG_SIZE, config.IMG_SIZE)
    kw = dict(input_names=["input"], output_names=["logits"], opset_version=config.TRT["onnx_opset"],
              dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, do_constant_folding=True)
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False   # TorchScript exporter: stable dynamic batch axis
    buf = io.BytesIO()
    with torch.no_grad():
        torch.onnx.export(m, (x,), buf, **kw)
    return buf.getvalue()


def _make_calibrator(trt, batches: List[torch.Tensor], cache: Dict[str, bytes]):
    kind = config.CALIB["trt_calibrator"]
    base = {"entropy": trt.IInt8EntropyCalibrator2, "minmax": trt.IInt8MinMaxCalibrator,
            "percentile": trt.IInt8LegacyCalibrator}[kind]
    bs = batches[0].shape[0]
    batches = [b.contiguous().float().cuda() for b in batches if b.shape[0] == bs]   # TRT needs full batches

    class _Calib(base):
        def __init__(self):
            base.__init__(self)
            self.i = 0

        def get_batch_size(self):
            return bs

        def get_batch(self, names):
            if self.i >= len(batches):
                return None
            ptr = int(batches[self.i].data_ptr())
            self.i += 1
            return [ptr]

        def read_calibration_cache(self):
            return None          # always calibrate from scratch (calibration is part of the measured step)

        def write_calibration_cache(self, data):
            cache["calib.cache"] = bytes(data)   # written to disk after the energy window

        # IInt8LegacyCalibrator (percentile) extras
        def get_quantile(self):
            return config.CALIB["trt_percentile"]

        def get_regression_cutoff(self):
            return 1.0

        def read_histogram_cache(self, length):
            return None

        def write_histogram_cache(self, data, length):
            return None

    return _Calib(), {"calibrator": kind, "calib_batch_size": bs, "calib_images": bs * len(batches),
                      "percentile": config.CALIB["trt_percentile"] if kind == "percentile" else None}


def build_trt_engine(model_fp32: nn.Module, precision: str,
                     calib_batches: Optional[List[torch.Tensor]] = None):
    """ONNX export + (INT8 calibration) + engine build, all in memory.
    Returns (files: {name: bytes}, info for meta.json). The caller writes files after the window."""
    trt = _trt()
    if not torch.cuda.is_available():
        raise BackendUnavailable("TensorRT needs CUDA")
    if precision not in ("fp32", "fp16", "int8"):
        raise ValueError(precision)
    explicit = precision == "int8" and config.TRT["int8_mode"] == "explicit"
    if precision == "int8" and not calib_batches:
        raise ValueError("INT8 engine needs calibration batches from the TRAINING split")
    cinfo = None
    if explicit:
        from . import qdq
        q = qdq.insert(copy.deepcopy(model_fp32).to(calib_batches[0].device))
        cinfo = {**qdq.calibrate(q, calib_batches), "calib_batch_size": len(calib_batches[0])}
        files: Dict[str, bytes] = {"model.onnx": export_onnx(q)}
        del q
    else:
        files = {"model.onnx": export_onnx(model_fp32)}
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 0
    if hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH"):
        flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)   # deprecated/no-op in TRT 10
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(files["model.onnx"]):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"ONNX parse failed: {errs}")
    cfg = builder.create_builder_config()
    if hasattr(cfg, "profiling_verbosity"):      # per-layer precisions for the engine inspector
        cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(config.TRT["workspace_gb"] * (1 << 30)))
    s = config.IMG_SIZE
    prof = builder.create_optimization_profile()
    prof.set_shape("input", (config.TRT["min_batch"], 3, s, s), (config.TRT["opt_batch"], 3, s, s),
                   (config.TRT["max_batch"], 3, s, s))
    cfg.add_optimization_profile(prof)
    info = {"trt_version": trt.__version__, "trt_profile": dict(config.TRT), "onnx_file": "model.onnx",
            "gpu_name": torch.cuda.get_device_name(), "gpu_capability": list(torch.cuda.get_device_capability()),
            "note": "engine is specific to this GPU architecture and TensorRT version"}
    if precision == "fp16":
        cfg.set_flag(trt.BuilderFlag.FP16)
    if precision == "int8":
        cfg.set_flag(trt.BuilderFlag.INT8)
        if config.TRT.get("int8_allow_fp16", True):
            cfg.set_flag(trt.BuilderFlag.FP16)   # layers without Q/DQ (LayerNorm, softmax, ...) may use FP16
        if not explicit:
            calib, cinfo = _make_calibrator(trt, calib_batches, files)
            cfg.int8_calibrator = calib
            cprof = builder.create_optimization_profile()
            bs = cinfo["calib_batch_size"]
            cprof.set_shape("input", (bs, 3, s, s), (bs, 3, s, s), (bs, 3, s, s))
            cfg.set_calibration_profile(cprof)
        info["calibration"] = cinfo
        info["trt_int8_mode"] = config.TRT["int8_mode"]
        info["int8_allow_fp16"] = bool(config.TRT.get("int8_allow_fp16", True))
    ser = builder.build_serialized_network(network, cfg)
    if ser is None:
        raise RuntimeError("TensorRT engine build failed")
    files["model.engine"] = bytes(ser)
    info["engine_bytes"] = len(files["model.engine"])
    return files, info


def inspect_trt_engine(engine_bytes: bytes, batch_size: Optional[int] = None) -> str:
    """JSON text of the engine inspector for a concrete input shape (with dynamic shapes the inspector only
    reports formats once an execution context has a shape)."""
    trt = _trt()
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(engine_bytes)
    if engine is None:
        raise RuntimeError("could not deserialize the engine for inspection")
    ctx = engine.create_execution_context()
    ctx.set_input_shape("input", (batch_size or config.TRT["opt_batch"], 3, config.IMG_SIZE, config.IMG_SIZE))
    ins = engine.create_engine_inspector()
    ins.execution_context = ctx
    return ins.get_engine_information(trt.LayerInformationFormat.JSON)


def trt_precision_report(model_fp32: nn.Module, precision: str, engine_bytes: bytes) -> Dict[str, object]:
    """meta.json fields describing what the engine really runs. An INT8 engine without INT8 weight layers is
    an error; individual layers that are not INT8 are listed and warned about."""
    other = {"fp32": "fp32", "fp16": "fp16",
             "int8": "fp16" if config.TRT.get("int8_allow_fp16", True) else "fp32"}[precision]
    rep = prec_mod.trt_report(model_fp32, inspect_trt_engine(engine_bytes), other)
    if precision == "int8":
        lp = rep["layer_precision"]
        if not any(p == "int8" for p in lp.values()):
            raise prec_mod.LayerSkippedError(f"TensorRT INT8 engine reports no INT8 conv/linear layer: {rep['weight_pct_by_precision']}")
        rep["layers_not_int8"] = {k: p for k, p in lp.items() if p != "int8"}
        if rep["layers_not_int8"]:
            warnings.warn(f"[backends] INT8 engine: {len(rep['layers_not_int8'])}/{len(lp)} conv/linear layers are not "
                          f"reported as INT8: {dict(list(rep['layers_not_int8'].items())[:6])}")
    return rep


class _TrtRunner:
    def __init__(self, engine_path: Path, device):
        trt = _trt()
        self.trt = trt
        self._mem0 = self._outside_torch_bytes(device)
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"could not deserialize {engine_path} (built on a different GPU/TensorRT version?)")
        self.ctx = self.engine.create_execution_context()
        self.device = torch.device(device)
        self._out_cache: Dict[int, torch.Tensor] = {}

    @staticmethod
    def _outside_torch_bytes(device) -> int:
        """GPU memory in use that PyTorch's allocator does not own (device-wide; the GPU must be otherwise idle)."""
        free, total = torch.cuda.mem_get_info(device)
        return int(total - free - torch.cuda.memory_reserved(device))

    def device_memory_bytes(self) -> int:
        """Memory TensorRT itself allocated since just before this engine was loaded: weights, activations
        and runtime. PyTorch's peak-memory counters cannot see any of it."""
        return self._outside_torch_bytes(self.device) - self._mem0

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        bs = x.shape[0]
        self.ctx.set_input_shape("input", tuple(x.shape))
        out = self._out_cache.get(bs)
        if out is None:
            out = torch.empty(tuple(self.ctx.get_tensor_shape("logits")), dtype=torch.float32, device=self.device)
            self._out_cache[bs] = out
        self.ctx.set_tensor_address("input", int(x.data_ptr()))
        self.ctx.set_tensor_address("logits", int(out.data_ptr()))
        stream = torch.cuda.current_stream(self.device)
        if not self.ctx.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return out.clone()


def _load_trt(d: Path, meta, device) -> LoadedModel:
    device = torch.device(device) if device else torch.device("cuda")
    runner = _TrtRunner(d / meta["files"]["engine"], device)
    return LoadedModel(runner, backend_name="tensorrt", precision=meta["precision"], device=device,
                       input_dtype=torch.float32, meta=meta)


# ---------------------------------------------------------------------------
# torchao (optional)
# ---------------------------------------------------------------------------
TORCHAO_MODES = {"fp32": "fp32", "int8wo": "int8", "int8da": "int8", "int4wo": "int4"}


def _torchao_config(mode: str):
    from torchao.quantization import quantize_  # noqa: F401
    import torchao.quantization as tq
    gs = config.TORCHAO["int4_group_size"]
    new = {"int8wo": "Int8WeightOnlyConfig", "int8da": "Int8DynamicActivationInt8WeightConfig",
           "int4wo": "Int4WeightOnlyConfig"}
    old = {"int8wo": "int8_weight_only", "int8da": "int8_dynamic_activation_int8_weight",
           "int4wo": "int4_weight_only"}
    if hasattr(tq, new[mode]):
        cls = getattr(tq, new[mode])
        return cls(group_size=gs) if mode == "int4wo" else cls()
    fn = getattr(tq, old[mode])
    return fn(group_size=gs) if mode == "int4wo" else fn()


def torchao_compiler_settings() -> None:
    """The torch.compile settings quantize_() applies. Called explicitly so the fp32 reference is compiled
    with exactly the same settings as the int8/int4 models."""
    from torchao.quantization.utils import recommended_inductor_config_setter
    recommended_inductor_config_setter()


def apply_torchao(model_fp32: nn.Module, mode: str, device="cuda", compile_mode: Optional[str] = None,
                  quant_config=None) -> nn.Module:
    """fp32 (compile only), int8wo, int8da or int4wo. Every nn.Linear is checked afterwards; a skipped layer
    raises precision.LayerSkippedError. `quant_config` overrides the config (CPU unit tests)."""
    try:
        from torchao.quantization import quantize_
    except Exception as e:  # noqa: BLE001
        raise BackendUnavailable(f"torchao not importable: {e}") from e
    dtype = torch.bfloat16 if mode == "int4wo" else torch.float32
    m = copy.deepcopy(model_fp32).eval().to(device=device, dtype=dtype)
    if mode != "fp32":
        if mode == "int4wo":
            gs = config.TORCHAO["int4_group_size"]
            bad = {n: l.in_features for n, l in m.named_modules() if isinstance(l, nn.Linear) and l.in_features % gs}
            if bad:
                raise prec_mod.LayerSkippedError(f"int4 group size {gs} does not divide the input width of {bad}; "
                                                 "torchao would silently skip these layers")
        quantize_(m, quant_config or _torchao_config(mode), filter_fn=lambda mod, fqn: isinstance(mod, nn.Linear))
        prec_mod.verify_all_linear(m, TORCHAO_MODES[mode])
    if compile_mode:
        torchao_compiler_settings()
        m = torch.compile(m, mode=compile_mode)
    return m


def _load_torchao(d: Path, meta, device) -> LoadedModel:
    device = torch.device(device) if device else torch.device("cuda")
    # the source is found next to this artifact, so a moved or renamed MEDCOMP_ROOT keeps working
    src_dir = d.parent / str(meta.get("source_model"))
    src = load(src_dir if (src_dir / artifacts.META).exists() else meta["source_dir"], device="cpu")
    torch.set_float32_matmul_precision("high")          # load() of the eager source reset it
    m = apply_torchao(src.module, meta["torchao_mode"], device, config.TORCHAO["compile_mode"])
    in_dtype = torch.bfloat16 if meta["torchao_mode"] == "int4wo" else torch.float32
    return LoadedModel(m, backend_name="torchao_gpu", precision=meta["precision"], device=device,
                       input_dtype=in_dtype, meta=meta, compiled=config.TORCHAO["compile_mode"])


def save_meta_only_artifact(meta: Dict[str, object], extra_files: Optional[Dict[str, str]] = None,
                            overwrite: bool = False) -> Path:
    d = artifacts.prepare_dir(config.artifact_dir(meta["dataset"], meta["model_id"]), overwrite)
    meta = dict(meta)
    meta["files"] = dict(extra_files or {})
    artifacts.write_meta(d, meta)
    return d


# ---------------------------------------------------------------------------
# One entry point for every reduced-precision / backend variant (used by quantize.py)
# ---------------------------------------------------------------------------
def build_variant(source_dir, precision: str, backend: str, *, torchao_mode: Optional[str] = None,
                  calib_n: int = config.CALIB["n_images"], calib_seed: int = config.EVAL_SEED,
                  overwrite: bool = False, reuse_existing: bool = False) -> Path:
    """Build `precision`/`backend` from an fp32 torch_eager artifact and save it as a new artifact.

    Energy accounting (Section 2.4/3.8): loading the source and the calibration images happens BEFORE
    the window; the window covers only the conversion (cast / PTQ calibration + convert + trace /
    ONNX export + engine build); files are written AFTER it. The step's energy is added to the
    source's compression energy, so a chain's energy is the sum of its steps.

    TensorRT unavailable -> INT8 falls back to torch_cpu INT8 (warning; requested_backend and
    fallback_reason recorded); fp32/fp16 raise BackendUnavailable for the caller to skip/record.
    """
    from . import data, energy  # local import: data pulls torchvision
    src_meta = artifacts.read_meta(source_dir)
    src_meta["_dir"] = str(source_dir)
    if src_meta["precision"] != "fp32" or src_meta["backend"] != "torch_eager":
        raise ValueError("variants are built from fp32 torch_eager source artifacts")
    family = src_meta["arch"]["family"]
    family = "resnet" if family == "resnet" else "vit"
    dataset = src_meta["dataset"]
    fp32 = build_module(src_meta, artifacts.load_state_dict(Path(source_dir) / src_meta["files"]["weights"]))
    requested_backend, fallback_reason = backend, ""

    if backend == "tensorrt" and not available()["tensorrt"]["ok"]:
        reason = available()["tensorrt"]["reason"]
        if precision == "int8":
            warnings.warn(f"[backends] TensorRT unavailable ({reason}); GPU INT8 falls back to torch_cpu INT8 "
                          f"for {src_meta['model_id']}")
            backend, fallback_reason = "torch_cpu", f"tensorrt unavailable: {reason}"
            existing = config.artifact_dir(dataset, artifacts.make_model_id(
                src_meta["source_arch"], chain_with(src_meta["method_chain"], "int8"), "int8", "torch_cpu",
                src_meta["seed"]))
            if (existing / artifacts.META).exists() and not overwrite:
                warnings.warn(f"[backends] fallback target already built: {existing.name}; reusing it")
                return existing
        else:
            raise BackendUnavailable(f"tensorrt {precision}: {reason}")
    if backend == "torchao_gpu" and not available()["torchao_gpu"]["ok"]:
        raise BackendUnavailable(f"torchao_gpu: {available()['torchao_gpu']['reason']}")

    suffix = ""
    if backend == "simulated":
        if precision != "int4" or family != "resnet":
            raise ValueError("the simulated backend is only for ResNet int4 weights")
        suffix = "sim"
    if backend == "torchao_gpu" and family == "resnet":
        raise ValueError("torchao quantizes nn.Linear only, i.e. just the final layer of a ResNet: not built")
    if backend == "torchao_gpu":
        if torchao_mode not in TORCHAO_MODES or TORCHAO_MODES[torchao_mode] != precision:
            raise ValueError(f"torchao mode {torchao_mode!r} does not match precision {precision}")
        suffix = "" if torchao_mode == "fp32" else torchao_mode[4:]   # 'wo' | 'da'
    meta = derived_meta(src_meta, precision, backend, suffix=suffix,
                        requested_backend=requested_backend, fallback_reason=fallback_reason)
    target = config.artifact_dir(dataset, meta["model_id"])
    if reuse_existing and not overwrite and (target / artifacts.META).exists():
        print(f"  exists, reusing {target.name}")
        return target
    ledger = energy.CompressionLedger(meta["model_id"])
    needs_calib = precision == "int8" and backend in ("tensorrt", "torch_cpu")
    calib_info = None
    if needs_calib:   # loaded/normalized BEFORE the window
        dev = "cuda" if backend == "tensorrt" else "cpu"
        calib = data.calibration_batches(dataset, dev, n=calib_n, seed=calib_seed)
        calib_info = {"n_images": int(sum(len(b) for b in calib)), "split": "train", "seed": calib_seed,
                      "batch_size": config.CALIB["batch_size"]}

    if backend == "torch_eager":
        dev = _default_device("torch_eager")
        fp32 = fp32.to(dev)
        with ledger.step(f"cast_{precision}"):
            out = eager_cast(fp32, precision)
        meta["backend_version"] = f"torch {torch.__version__}"
        meta.update(prec_mod.torch_report(out))
        add_step(meta, f"{precision}_cast", ledger)
        return artifacts.save_torch_artifact(out, meta, overwrite=overwrite)

    if backend == "simulated":        # accuracy-only: no energy window, no size claim
        sim = prec_mod.simulate_int4_weights(copy.deepcopy(fp32).cpu().float().eval())
        rep = prec_mod.torch_report(sim)
        meta.update(simulated=True, accuracy_only=True, stored_dtype="float32 (simulated int4)",
                    layer_precision={k: "int4 (simulated)" for k in rep["layer_precision"]},
                    weight_pct_by_precision={"int4 (simulated)": 100.0}, precision_source="fake quantization",
                    weight_bytes_kind="stored fp32 bytes; simulated int4 has no real size",
                    compression_energy_J=float("nan"), compression_energy_J_raw=float("nan"),
                    note="per-output-channel symmetric int4 weights, fp32 activations; accuracy only")
        return artifacts.save_torch_artifact(sim, meta, overwrite=overwrite)

    if backend == "torch_cpu":
        example = torch.randn(1, 3, config.IMG_SIZE, config.IMG_SIZE)
        with ledger.step(f"cpu_{precision}", domain="cpu"):
            if precision == "int8":
                qm, qinfo = quantize_cpu_int8(fp32, family, calib)
            elif precision == "fp32":
                qm, qinfo = copy.deepcopy(fp32).cpu().float().eval(), {"quant_mode": "none"}
            else:
                raise ValueError(f"torch_cpu supports fp32/int8, not {precision}")
            ts = _trace_freeze(qm, example)
        meta.update(qinfo)
        if calib_info:
            meta["calibration"] = {**calib_info, "method": qinfo.get("quant_mode")}
        add_step(meta, f"cpu_{precision}" + ("_ptq" if precision == "int8" else "_trace"), ledger)
        return save_cpu_artifact(qm, ts, meta, overwrite=overwrite)

    if backend == "tensorrt":
        with ledger.step(f"trt_{precision}"):
            files, info = build_trt_engine(fp32, precision, calib if needs_calib else None)
        meta.update({k: v for k, v in info.items() if k != "calibration"})
        if needs_calib:
            meta["calibration"] = {**calib_info, **info["calibration"]}
        meta["backend_version"] = f"tensorrt {info['trt_version']}"
        meta.update(trt_precision_report(fp32, precision, files["model.engine"]))     # after the energy window
        add_step(meta, f"trt_{precision}_build", ledger)
        d = artifacts.prepare_dir(config.artifact_dir(dataset, meta["model_id"]), overwrite)
        for name, blob in files.items():
            artifacts.atomic_bytes(d / name, blob)
        meta["files"] = {"engine": "model.engine", "onnx": "model.onnx"}
        artifacts.write_meta(d, meta)
        return d

    if backend == "torchao_gpu":
        with ledger.step(f"torchao_{torchao_mode}"):
            qm = apply_torchao(fp32, torchao_mode, "cuda", compile_mode=None)     # raises if a layer is skipped
        meta["torchao_mode"] = torchao_mode
        meta["compile_mode"] = config.TORCHAO["compile_mode"]
        meta["backend_version"] = f"torchao {available()['torchao_gpu']['version']} / torch {torch.__version__}"
        meta.update(prec_mod.torch_report(qm))
        meta["weight_bytes"] = prec_mod.torchao_bytes(qm)
        meta["weight_bytes_kind"] = "measured from the tensors torchao stores (packed weights, scales, zero points)"
        meta["note"] = "rebuilt from source_dir at load; torch.compile cost is per-process, not compression"
        add_step(meta, f"torchao_{torchao_mode}", ledger)
        return save_meta_only_artifact(meta, overwrite=overwrite)

    raise ValueError(backend)


def _inference_code_sha() -> str:
    """Hash of the code that turns a stored artifact into logits: after a fix there, stored logits are not reused."""
    here, h = Path(__file__).parent, hashlib.sha1()
    for f in ("backends.py", "data.py", "models.py", "precision.py"):
        h.update((here / f).read_bytes())
    return h.hexdigest()[:12]


def evaluate_artifact(artifact_dir, split: str = "test", batch_size: int = config.EVAL_BATCH_SIZE,
                      max_batches: Optional[int] = None, precision: Optional[str] = None, device=None):
    """Evaluate an artifact through its ACTUAL backend on the cached split (never timed).
    Returns (metrics.EvalResult, LoadedModel)."""
    from . import data, metrics
    lm = load(artifact_dir, precision=precision, device=device)
    di = data.info(lm.meta["dataset"])
    # A saved artifact never changes, so its test logits are stored next to it: the results row, the bootstrap and
    # the precision sweep share ONE pass over the full test set (hours, for the CPU variants).
    cache = Path(artifact_dir) / "test_logits.npz" if split == "test" and precision is None and device is None else None
    key = f"{lm.meta['created']}|{max_batches}|{data._source_fingerprint(di.name)}|{_inference_code_sha()}"
    if cache is not None and cache.exists():
        try:
            z = np.load(cache)
            if str(z["key"]) == key:
                return metrics.EvalResult(z["logits"], z["labels"], metrics.compute(z["logits"], z["labels"], di.task, di.num_classes)), lm
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"[backends] unreadable {cache} ({e}); evaluating again")
    batches = data.iter_cached(di.name, split, batch_size, lm.device, torch.float32, max_batches=max_batches)
    res = metrics.evaluate(lm, batches, di.task, di.num_classes, context=lm.model_id)
    if cache is not None:
        buf = io.BytesIO()
        np.savez_compressed(buf, logits=res.logits, labels=res.labels, key=np.array(key))
        artifacts.atomic_bytes(cache, buf.getvalue())
    return res, lm


def result_row(artifact_dir, baseline_meta: Dict[str, object], max_batches: Optional[int] = None,
               **extra) -> Dict[str, object]:
    """One results row: test metrics through the artifact's actual backend, measured static fields,
    reductions vs. the matched baseline, and compression energy. Shared by both pipelines."""
    from . import metrics
    res, lm = evaluate_artifact(artifact_dir, "test", max_batches=max_batches)
    m = lm.meta
    row = {**lm.row_fields(), "target_prune_ratio": m.get("target_prune_ratio"),
           "param_reduction_pct": 100.0 * (1 - m["params"] / baseline_meta["params"]),
           "weight_bytes_reduction_pct": 100.0 * (1 - m["weight_bytes"] / baseline_meta["weight_bytes"]),
           "flops_reduction_pct": 100.0 * (1 - m["flops"] / baseline_meta["flops"]),
           "baseline_model": baseline_meta["model_id"], "student_init": m.get("student_init"),
           "teacher_model": m.get("teacher_model"), "student_baseline_model": m.get("student_baseline_model"),
           "compression_energy_J": m.get("compression_energy_J"),
           "compression_energy_J_raw": m.get("compression_energy_J_raw"),
           "compression_wall_s": m.get("compression_wall_s"),
           "selection_eval_energy_J": m.get("selection_eval_energy_J"),
           "achieved_unit_ratio": m.get("achieved_unit_ratio"), "simulated": bool(m.get("simulated")),
           "weight_pct_by_precision": json.dumps(m.get("weight_pct_by_precision") or {}), **extra,
           **metrics.prefixed(res.metrics, "test_")}
    print(f"  {row['model_id']}: test auc_macro={res.metrics['auc_macro']:.4f} params={m['params']:,} "
          f"E_comp={row['compression_energy_J']} J")
    return row


def describe_available() -> str:
    return json.dumps(available(), indent=2, default=str)
