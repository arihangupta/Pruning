"""Readers for the pipeline's own outputs (results_v2/ and models_v2/), shared by parity_analysis.py,
impact_analysis.py, make_figures.py and make_paper_tables.py. Nothing here reads legacy files or
hard-codes a measured number.

Matching rule used everywhere (review 2.7 / Section 6): a model's reference is its matched baseline (the
'baseline' chain of its baseline_model's source arch; for ViT KD students the teacher) at fp32 on the SAME
backend and seed. Model ids repeat across datasets, so every lookup is keyed by dataset.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from . import artifacts, config


def eff_dir() -> Path:
    return config.RESULTS_ROOT / "efficiency"


def read_csv(path: Path) -> pd.DataFrame:
    """Missing file, or one written from an empty table (no header at all): an empty DataFrame."""
    try:
        return pd.read_csv(path) if Path(path).exists() else pd.DataFrame()
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def metas(dataset: str) -> Dict[str, dict]:
    return {m["model_id"]: m for m in artifacts.list_metas(dataset)}


def env() -> dict:
    p = eff_dir() / "env.json"
    return json.loads(p.read_text()) if p.exists() else {}


def family(meta: dict) -> str:
    fam = meta["arch"]["family"]
    return next((k for k, v in artifacts.FAMILIES.items() if fam in v), fam)


def method_of(meta: dict) -> str:
    """Base compression method without ratio or precision suffix: baseline, baseline_ft, pruning,
    pruning_kd, kd (ViT 'kd-<student>' -> 'kd')."""
    c = artifacts.base_chain(meta["method_chain"])
    for name in ("pruning_kd", "pruning", "baseline_ft", "baseline"):
        if c.startswith(name):
            return name
    return "kd" if c.startswith("kd") else c


def reference_id(meta: dict, all_metas: Dict[str, dict]) -> Optional[str]:
    """fp32 'baseline' of the matched baseline's source arch, on the same backend and seed."""
    base_id = meta.get("baseline_model") or (meta["model_id"] if method_of(meta) == "baseline" else None)
    base = all_metas.get(base_id) if base_id else None
    if base is None:
        return None
    for m in all_metas.values():
        if (m["source_arch"] == base["source_arch"] and artifacts.base_chain(m["method_chain"]) == "baseline"
                and m["precision"] == "fp32" and m["backend"] == meta["backend"] and m["seed"] == meta["seed"]):
            return m["model_id"]
    return None


def energy_reps(dataset: Optional[str] = None, column: str = None) -> pd.DataFrame:
    """Repeat-level energy per image at the parity reference batch size: columns dataset, model_id, rep, e.
    GPU backends: GPU energy at PARITY.ref_batch_size_gpu (eager, not compiled). torch_cpu: CPU energy at
    ref_batch_size_cpu with the configured thread setting."""
    column = column or config.PARITY["energy_column"]
    e = read_csv(eff_dir() / "energy.csv")
    if e.empty:
        return pd.DataFrame(columns=["dataset", "model_id", "rep", "e", "batch_size", "backend"])
    if dataset:
        e = e[e["dataset"] == dataset]
    e = e[e.get("compiled", pd.Series("", index=e.index)).fillna("") == ""]
    gpu = e[(e["backend"] != "torch_cpu") & (e["batch_size"] == config.PARITY["ref_batch_size_gpu"])]
    cpu = e[(e["backend"] == "torch_cpu") & (e["batch_size"] == config.PARITY["ref_batch_size_cpu"])]
    if not cpu.empty and "threads" in cpu:
        th = cpu.groupby(["dataset", "model_id"])["threads"].transform("max" if config.PARITY["cpu_threads"] == "physical" else "min")
        cpu = cpu[cpu["threads"] == th]
    out = pd.concat([gpu, cpu])
    return out.assign(e=pd.to_numeric(out[column], errors="coerce"))[["dataset", "model_id", "rep", "e", "batch_size", "backend"]]


def boot_mean(x: np.ndarray, n: int, rng) -> np.ndarray:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.full(n, np.nan)
    return x[rng.integers(0, x.size, size=(n, x.size))].mean(axis=1)


def ci(v: np.ndarray, level=config.CI_LEVEL):
    """Percentile CI that keeps +inf (no parity in that resample) instead of dropping it."""
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return np.nan, np.nan
    v = np.sort(v)                     # order statistics: interpolating between inf values would give NaN
    n = v.size
    lo = v[max(0, int(np.floor((1 - level) / 2 * (n - 1))))]
    hi = v[min(n - 1, int(np.ceil((1 + level) / 2 * (n - 1))))]
    return float(lo), float(hi)


def bootstrap_metric(dataset: str, metric: str) -> pd.DataFrame:
    """Point estimate + CI per model from bootstrap_eval.py (<ds>_ci.csv)."""
    c = read_csv(config.RESULTS_ROOT / "bootstrap" / f"{dataset}_ci.csv")
    return c[c["metric"] == metric] if not c.empty else c


def accuracy_metric(dataset: str) -> str:
    from .metrics import HEADLINE_ACCURACY
    return HEADLINE_ACCURACY["multilabel" if dataset in config.MULTI_LABEL_DATASETS else "multiclass"]


def accuracy_label(dataset: str) -> str:
    from .metrics import ACCURACY_LABEL
    return ACCURACY_LABEL[accuracy_metric(dataset)]
