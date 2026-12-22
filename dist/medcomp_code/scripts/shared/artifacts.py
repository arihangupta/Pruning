"""Model artifacts: one folder per model, with meta.json and the weights/engine.

    MODELS_ROOT/<dataset>/<model_id>/
        meta.json        everything needed to rebuild, load, group and compare the model
        weights.pt       state_dict in the STORED dtype (torch_eager; weights only)
        model.ts         TorchScript (torch_cpu int8)
        model.engine     serialized TensorRT engine (+ model.onnx, calib.cache)

Model identifier (used for ALL grouping/matching; never substring matching):
    <source_arch>__<method_chain>__<precision>__<backend>__s<seed>
    e.g. resnet50__baseline__fp32__torch_eager__s42
         resnet50__prune0.5+int8__int8__tensorrt__s42
         vit_base__kd(vit_tiny)__fp16__torch_eager__s42

Measured fields that replace the legacy hand-written "sparsity" labels:
    params, param_reduction_pct (vs. the source baseline), weight_bytes (stored dtype),
    flops (per image, FlopCounterMode, fp32 graph), target_prune_ratio (pruning only).
"""
from __future__ import annotations

import datetime as _dt
import io
import json
import logging
import os
import re
import subprocess
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import torch
import torch.nn as nn

from . import config

META = "meta.json"
WEIGHTS = "weights.pt"
SCHEMA_VERSION = 2


# ---------------------------------------------------------------------------
# Identifiers
# ---------------------------------------------------------------------------
def make_model_id(source_arch: str, method_chain: str, precision: str, backend: str, seed: int) -> str:
    for part in (source_arch, method_chain, precision, backend):
        if "__" in part or "/" in part:
            raise ValueError(f"invalid id component {part!r}")
    if precision not in config.PRECISIONS:
        raise ValueError(f"precision {precision!r} not in {config.PRECISIONS}")
    if backend not in config.BACKENDS:
        raise ValueError(f"backend {backend!r} not in {config.BACKENDS}")
    return f"{source_arch}__{method_chain}__{precision}__{backend}__s{int(seed)}"


def parse_model_id(model_id: str) -> Dict[str, object]:
    src, chain, prec, backend, seed = model_id.split("__")
    return {"source_arch": src, "method_chain": chain, "precision": prec, "backend": backend,
            "seed": int(seed.lstrip("s"))}


PRECISION_STEP_RE = re.compile(r"^(fp32|fp16|amp_fp16|bf16|int8|int4)(wo|da|sim)?$")


def base_chain(method_chain: str) -> str:
    """Chain without precision steps, e.g. 'prune0.5+int8' -> 'prune0.5', 'baseline+int4wo' -> 'baseline'."""
    steps = [s for s in method_chain.split("+") if not PRECISION_STEP_RE.match(s)]
    return "+".join(steps) or "baseline"


# ---------------------------------------------------------------------------
# Size / params / FLOPs
# ---------------------------------------------------------------------------
def _tensor_bytes(t) -> int:
    if isinstance(t, torch.Tensor):
        n = t.numel() * t.element_size()
        if t.is_quantized:
            try:
                if t.qscheme() in (torch.per_channel_affine, torch.per_channel_symmetric,
                                   torch.per_channel_affine_float_qparams):
                    n += _tensor_bytes(t.q_per_channel_scales()) + _tensor_bytes(t.q_per_channel_zero_points())
                else:
                    n += 8 + 8  # one scale + one zero point
            except Exception:  # noqa: BLE001
                pass
        return n
    if isinstance(t, (list, tuple)):
        return sum(_tensor_bytes(x) for x in t)
    if isinstance(t, dict):
        return sum(_tensor_bytes(x) for x in t.values())
    # torch.ao packed params (quantized Linear) expose their tensors via __getstate__/unpack
    for attr in ("unpack", "__getstate__"):
        fn = getattr(t, attr, None)
        if callable(fn):
            try:
                return _tensor_bytes(fn())
            except Exception:  # noqa: BLE001
                continue
    return 0


def weight_bytes(model_or_state) -> int:
    """Bytes of all weights + buffers in their stored dtype (no optimizer state, no pickle overhead)."""
    sd = model_or_state.state_dict() if isinstance(model_or_state, nn.Module) else model_or_state
    return int(sum(_tensor_bytes(v) for v in sd.values()))


def serialized_bytes(model_or_state) -> int:
    sd = model_or_state.state_dict() if isinstance(model_or_state, nn.Module) else model_or_state
    buf = io.BytesIO()
    torch.save(sd, buf)
    return buf.tell()


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def count_flops(model: nn.Module, img_size: int = config.IMG_SIZE, device: str = "cpu") -> float:
    """FLOPs per image (FlopCounterMode counts multiply and add separately, i.e. 2*MACs) of the
    fp32 graph. Reduced-precision / TensorRT variants reuse the FP32 count of the same graph."""
    import copy
    m = copy.deepcopy(model).float().to(device).eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    try:
        from torch.utils.flop_counter import FlopCounterMode   # torch >= 2.1
    except ImportError:
        FlopCounterMode = None
    if FlopCounterMode is not None:
        fc = FlopCounterMode(display=False)
        with fc, torch.inference_mode():
            m(x)
        FLOPS_TOOL[0] = "FlopCounterMode"
        return float(fc.get_total_flops())
    # torch < 2.1: torchprofile (the counter the legacy scripts used) reports MACs -> FLOPs = 2*MACs
    from torchprofile import profile_macs
    logging.getLogger(__name__).warning("FlopCounterMode unavailable (torch<2.1); using torchprofile 2*MACs")
    FLOPS_TOOL[0] = "torchprofile_2xMACs"
    with torch.no_grad():
        return 2.0 * float(profile_macs(m, x))


FLOPS_TOOL = ["FlopCounterMode"]     # the tool actually used, recorded in meta as flops_tool


def measured_fields(model: nn.Module, baseline_params: Optional[int] = None,
                    flops: Optional[float] = None) -> Dict[str, object]:
    p = count_params(model)
    out = {"params": p, "weight_bytes": weight_bytes(model),
           "flops": count_flops(model) if flops is None else float(flops), "flops_tool": FLOPS_TOOL[0]}
    out["param_reduction_pct"] = (100.0 * (1 - p / baseline_params)) if baseline_params else 0.0
    return out


# ---------------------------------------------------------------------------
# Saving / loading
# ---------------------------------------------------------------------------
def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(__file__),
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:  # noqa: BLE001 - not a git checkout: the code zip carries the commit it was made from
        try:
            v = json.loads((config.REPO_ROOT / "CODE_VERSION.json").read_text())
            return v["git_commit"] + ("+local-changes:" + v["code_sha"] if v.get("dirty") else "")
        except Exception:  # noqa: BLE001
            return "unknown"


REQUIRED_META = ["model_id", "dataset", "arch", "source_arch", "source_model", "method_chain", "precision",
                 "backend", "stored_dtype", "seed", "params", "weight_bytes", "flops",
                 "compression_energy_J", "compression_wall_s", "files"]


def new_meta(*, dataset: str, arch: dict, source_arch: str, method_chain: str, precision: str, backend: str,
             seed: int, source_model: Optional[str], **extra) -> Dict[str, object]:
    meta = {
        "schema": SCHEMA_VERSION,
        "model_id": make_model_id(source_arch, method_chain, precision, backend, seed),
        "dataset": dataset, "task": "multilabel" if dataset in config.MULTI_LABEL_DATASETS else "multiclass",
        "arch": arch, "source_arch": source_arch, "source_model": source_model,
        "method_chain": method_chain, "precision": precision, "backend": backend,
        "stored_dtype": config.STORED_DTYPE[precision], "seed": int(seed),
        "calibration": None, "student_init": None, "target_prune_ratio": None,
        "compression_energy_J": 0.0, "compression_energy_J_raw": 0.0, "compression_wall_s": 0.0,
        "compression_steps": [],
        "created": _dt.datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit(),
        "torch_version": torch.__version__, "timm_version": _timm_version(),
        "config": config.as_dict(),
    }
    meta.update(extra)
    return meta


def _timm_version():
    try:
        import timm
        return timm.__version__
    except Exception:  # noqa: BLE001
        return None


def _json_default(o):
    if isinstance(o, Path):
        return str(o)
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def atomic_text(path, text: str) -> Path:
    """Write to a temporary file, flush to disk, rename. A crash leaves the old file or the new one."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


def atomic_bytes(path, blob: bytes) -> Path:
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        f.write(blob)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


def atomic_torch_save(obj, path) -> Path:
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


def atomic_csv(df, path) -> Path:
    return atomic_text(path, df.to_csv(index=False))


def merge_csv(df, path, keys) -> Path:
    """Replace the rows of `path` that have the same keys as `df`, keep all others. Lets many small jobs
    share one per-dataset table without overwriting each other's rows."""
    import pandas as pd
    path = Path(path)
    if path.exists() and path.stat().st_size and not df.empty:
        old = pd.read_csv(path)
        ks = [k for k in keys if k in old and k in df]
        new = set(map(tuple, df[ks].astype(str).values))
        df = pd.concat([old[[t not in new for t in map(tuple, old[ks].astype(str).values)]], df], ignore_index=True)
    elif df.empty and path.exists():
        return path
    return atomic_csv(df, path)


def write_meta(d: Path, meta: Dict[str, object]) -> None:
    missing = [k for k in REQUIRED_META if k not in meta]
    if missing:
        raise ValueError(f"meta.json missing required fields: {missing}")
    atomic_text(Path(d) / META, json.dumps(meta, indent=2, default=_json_default, sort_keys=False))


def read_meta(d) -> Dict[str, object]:
    return json.loads((Path(d) / META).read_text())


def prepare_dir(d, overwrite: bool = False) -> Path:
    d = config.assert_new_output_path(Path(d))
    if (d / META).exists() and not overwrite:
        raise FileExistsError(f"Artifact already exists: {d} (never overwritten; delete it manually or use a new id)")
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_torch_artifact(model: nn.Module, meta: Dict[str, object], d: Optional[Path] = None,
                        overwrite: bool = False) -> Path:
    """Weights-only save (state_dict in the stored dtype) + meta.json. Never saves optimizer state."""
    d = prepare_dir(d or config.artifact_dir(meta["dataset"], meta["model_id"]), overwrite)
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    atomic_torch_save(sd, d / WEIGHTS)
    meta = dict(meta)
    meta.setdefault("params", count_params(model))
    meta["weight_bytes"] = weight_bytes(sd)
    meta["file_bytes"] = (d / WEIGHTS).stat().st_size
    meta["files"] = {"weights": WEIGHTS}
    if "layer_precision" not in meta:
        from . import precision
        meta.update(precision.torch_report(model))
    write_meta(d, meta)
    return d


def load_state_dict(path) -> Dict[str, torch.Tensor]:
    """Weights-only load (weights_only=True: no arbitrary pickles)."""
    return torch.load(path, map_location="cpu", weights_only=True)


def save_trainstate(dataset: str, model_id: str, state: Dict[str, object]) -> Path:
    """Optimizer/scheduler/epoch state, kept OUT of the deployable artifact."""
    p = config.trainstate_path(dataset, model_id)
    config.assert_new_output_path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    return atomic_torch_save(state, p)


def iter_artifacts(dataset: Optional[str] = None, root: Optional[Path] = None) -> Iterable[Path]:
    """Artifact folders under MODELS_ROOT (the pipeline only ever sees its own outputs)."""
    r = Path(root) if root else Path(config.MODELS_ROOT)
    pattern = f"{dataset}/*/{META}" if dataset else f"*/*/{META}"
    for m in sorted(r.glob(pattern)):
        yield m.parent


def list_metas(dataset: Optional[str] = None, root: Optional[Path] = None) -> List[Dict[str, object]]:
    out = []
    for d in iter_artifacts(dataset, root):
        m = read_meta(d)
        m["_dir"] = str(d)
        out.append(m)
    return out


FAMILIES = {"cnn": {"resnet"}, "vit": {"timm_vit", "deploy_vit"}}


def select(dataset: str, family: str = "all", model_filter=None, backends=None, precisions=None,
           fp32_sources_only: bool = False, chains=None, archs=None) -> List[Dict[str, object]]:
    """Metas filtered by architecture family / exact model ids / backend / precision /
    base method chain (e.g. 'baseline', 'pruning0.5', 'kd-vit_tiny') / source architecture."""
    out = []
    for m in list_metas(dataset):
        if family != "all" and m["arch"]["family"] not in FAMILIES[family]:
            continue
        if model_filter and m["model_id"] not in model_filter:      # exact ids, never substrings
            continue
        if backends and m["backend"] not in backends:
            continue
        if precisions and m["precision"] not in precisions:
            continue
        if fp32_sources_only and not (m["precision"] == "fp32" and m["backend"] == "torch_eager"):
            continue
        if chains and base_chain(m["method_chain"]) not in chains:
            continue
        if archs and m["source_arch"] not in archs:
            continue
        out.append(m)
    return out


def references(meta: Dict[str, object]) -> List[tuple]:
    """(kind, model_id) of the models a model is compared against (review 2.7): its own baseline;
    for KD students also the student-architecture baseline; for precision variants also their fp32
    torch_eager source."""
    refs = []
    if meta.get("baseline_model") and meta["baseline_model"] != meta["model_id"]:
        refs.append(("baseline", meta["baseline_model"]))
    if meta.get("student_baseline_model"):
        refs.append(("student_arch_baseline", meta["student_baseline_model"]))
    if meta.get("source_model") and meta["precision"] != "fp32" and meta["source_model"] not in [r[1] for r in refs]:
        refs.append(("fp32_source", meta["source_model"]))
    return refs


def find_baseline(dataset: str, source_arch: str, seed: int) -> Optional[Path]:
    """fp32 torch_eager baseline artifact trained by CNN_train.py / ViT_imgnet_train.py, or None."""
    d = Path(config.MODELS_ROOT) / dataset / make_model_id(source_arch, "baseline", "fp32", "torch_eager", seed)
    return d if (d / META).exists() else None
