"""Shape signatures for efficiency-benchmark deduplication.

A variant's signature is a hash of every parameter/buffer shape of its architecture EXCLUDING the
classification head, plus its precision (runtime mode included, e.g. amp_fp16) and backend. Variants with
the same signature run the same kernels on the same tensor shapes, so they are benchmarked once and the
result is mapped to every (dataset, variant) that shares it (the head is a single small Linear layer; the
check that head size changes latency/energy by < 1% is in validate_protocol.py --head_check).

The head is found generically: the model is built twice with different class counts and every tensor
whose shape changes is the head. Shapes come from meta["arch"], so no weights are loaded. Weights
(e.g. which channels pruning kept, or INT8 calibration scales) do not enter the signature.
"""
from __future__ import annotations

import copy
import hashlib
import json
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch

from . import config, models

_CACHE: Dict[str, Tuple[str, List[str]]] = {}


def _shapes(arch: dict, num_classes: int) -> Dict[str, tuple]:
    a = copy.deepcopy(arch)
    a["num_classes"] = num_classes
    try:
        with torch.device("meta"):
            m = models.build(a)
    except Exception:  # noqa: BLE001 - builders that cannot run on the meta device
        m = models.build(a)
    return {k: tuple(v.shape) for k, v in m.state_dict().items()}


def body_hash(arch: dict) -> Tuple[str, List[str]]:
    """(hash of non-head shapes, names of the head tensors). Cached per architecture."""
    key = json.dumps({k: v for k, v in arch.items() if k != "num_classes"}, sort_keys=True, default=str)
    if key not in _CACHE:
        a, b = _shapes(arch, 2), _shapes(arch, 3)
        head = sorted(k for k in a if a[k] != b.get(k))
        body = sorted((k, a[k]) for k in a if k not in head)
        _CACHE[key] = (hashlib.sha1(json.dumps(body).encode()).hexdigest()[:12], head)
    return _CACHE[key]


def signature(meta: dict, precision: Optional[str] = None) -> str:
    """'<body hash>:<precision>:<backend>'. `precision` overrides for runtime modes (amp_fp16)."""
    h, _ = body_hash(meta["arch"])
    return f"{h}:{precision or meta['precision']}:{meta['backend']}"


def assign(metas: List[dict], runtime_modes: Optional[List[str]] = None) -> pd.DataFrame:
    """One row per (dataset, model_id[, runtime mode]) with its signature and the representative variant
    that is measured for it. Representative = first dataset in config.DATASETS order, then the smallest
    model_id, so the choice is deterministic and stable across reruns."""
    runtime_modes = runtime_modes or []
    rows = []
    for m in metas:
        precs = [m["precision"]]
        if m["backend"] == "torch_eager" and m["precision"] == "fp32":
            precs += list(runtime_modes)
        for p in precs:
            rows.append({"dataset": m["dataset"], "model_id": m["model_id"], "run_precision": p,
                         "precision": m["precision"], "backend": m["backend"], "source_arch": m["source_arch"],
                         "method_chain": m["method_chain"], "family": m["arch"]["family"],
                         "params": m.get("params"), "signature": signature(m, p), "_dir": m["_dir"]})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    order = {d: i for i, d in enumerate(config.DATASETS)}
    df["_ds_order"] = df["dataset"].map(order).fillna(len(order))
    df = df.sort_values(["signature", "_ds_order", "model_id"])
    first = df.groupby("signature").head(1).set_index("signature")
    df["measured_on_dataset"] = df["signature"].map(first["dataset"])
    df["measured_model_id"] = df["signature"].map(first["model_id"])
    df["measured_dir"] = df["signature"].map(first["_dir"])
    df["is_representative"] = (df["dataset"] == df["measured_on_dataset"]) & (df["model_id"] == df["measured_model_id"])
    df["n_sharing"] = df.groupby("signature")["model_id"].transform("size")
    return df.drop(columns="_ds_order").reset_index(drop=True)
