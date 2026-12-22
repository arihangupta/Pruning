"""The ONLY place classification metrics are computed. Every script imports this.

Multiclass (BloodMNIST, DermaMNIST, PathMNIST):
    auc_macro        one-vs-rest ROC AUC, unweighted mean over classes   <- PRIMARY
    auc_weighted     one-vs-rest ROC AUC weighted by class prevalence    (secondary column)
    accuracy         top-1 accuracy
    f1_macro         macro F1 over all classes (argmax predictions, zero_division=0)
    auc_class_<c>    per-class OvR AUC

Multi-label (ChestMNIST, 14 labels; sigmoid, threshold 0.5):
    auc_macro        unweighted mean of per-label ROC AUC                <- PRIMARY
    auc_label_<i>    per-label ROC AUC
    label_acc        mean per-label accuracy (1 - Hamming loss) = MedMNIST's official "ACC" for ChestMNIST
                     and the legacy scripts' "acc". The ONLY multi-label accuracy reported anywhere. Most
                     labels are rare, so predicting "no finding" already scores ~0.95: read it with AUC.
    f1_macro         macro F1 over labels

Both: loss (CE or BCE from the same logits), n, n_auc_classes (classes with both outcomes).

AUC is the Mann-Whitney statistic with average ranks for ties, which equals
sklearn.metrics.roc_auc_score; a class with only one outcome in the sample gets NaN and is
excluded from the macro mean (n_auc_classes records how many were used). Metrics are
computed once from one pass of logits (`evaluate`) - never from a second pass.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, Tuple

import numpy as np
from scipy.stats import rankdata

PRIMARY_METRIC = "auc_macro"
# The one accuracy metric per task, used by every table, figure and bootstrap.
HEADLINE_ACCURACY = {"multiclass": "accuracy", "multilabel": "label_acc"}
ACCURACY_LABEL = {"accuracy": "top-1 accuracy", "label_acc": "mean per-label accuracy (MedMNIST ACC)"}


class NonFiniteOutputError(RuntimeError):
    """Raised when a model produces NaN/Inf outputs. Batches are never silently skipped."""


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def logits_to_probs(logits: np.ndarray, task: str) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    if task == "multilabel":
        return 1.0 / (1.0 + np.exp(-z))
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def binary_auc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y).astype(bool)
    n_pos = int(y.sum())
    n_neg = y.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _f1_from_counts(tp, fp, fn) -> np.ndarray:
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)


def _loss(probs: np.ndarray, labels: np.ndarray, task: str) -> float:
    eps = 1e-12
    if task == "multilabel":
        p = np.clip(probs, eps, 1 - eps)
        return float(-np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p)))
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(labels)), labels], eps, 1.0))))


# ---------------------------------------------------------------------------
# Main entry points
# ---------------------------------------------------------------------------
def metrics_from_probs(probs: np.ndarray, labels: np.ndarray, task: str, num_classes: int,
                       per_class: bool = True) -> Dict[str, float]:
    labels = np.asarray(labels)
    out: Dict[str, float] = {"n": int(len(labels))}
    if task == "multiclass":
        labels = labels.astype(np.int64).reshape(-1)
        aucs = np.array([binary_auc(labels == c, probs[:, c]) for c in range(num_classes)])
        prev = np.bincount(labels, minlength=num_classes).astype(np.float64)
        valid = ~np.isnan(aucs)
        out["auc_macro"] = float(np.mean(aucs[valid])) if valid.any() else float("nan")
        out["auc_weighted"] = float(np.sum(aucs[valid] * prev[valid]) / prev[valid].sum()) if valid.any() else float("nan")
        pred = probs.argmax(axis=1)
        out["accuracy"] = float(np.mean(pred == labels))
        tp = np.bincount(labels[pred == labels], minlength=num_classes).astype(float)
        fp = np.bincount(pred, minlength=num_classes).astype(float) - tp
        fn = prev - tp
        out["f1_macro"] = float(np.mean(_f1_from_counts(tp, fp, fn)))
        out["n_auc_classes"] = int(valid.sum())
        if per_class:
            for c in range(num_classes):
                out[f"auc_class_{c}"] = float(aucs[c])
    elif task == "multilabel":
        labels = labels.astype(np.float64)
        aucs = np.array([binary_auc(labels[:, i] > 0.5, probs[:, i]) for i in range(num_classes)])
        valid = ~np.isnan(aucs)
        out["auc_macro"] = float(np.mean(aucs[valid])) if valid.any() else float("nan")
        pred = probs >= 0.5
        truth = labels > 0.5
        out["label_acc"] = float(np.mean(pred == truth))
        tp = np.sum(pred & truth, axis=0).astype(float)
        fp = np.sum(pred & ~truth, axis=0).astype(float)
        fn = np.sum(~pred & truth, axis=0).astype(float)
        out["f1_macro"] = float(np.mean(_f1_from_counts(tp, fp, fn)))
        out["n_auc_classes"] = int(valid.sum())
        if per_class:
            for i in range(num_classes):
                out[f"auc_label_{i}"] = float(aucs[i])
    else:
        raise ValueError(f"Unknown task {task!r}")
    out["loss"] = _loss(probs, labels if task == "multilabel" else labels.astype(np.int64), task)
    return out


def compute(logits: np.ndarray, labels: np.ndarray, task: str, num_classes: int,
            per_class: bool = True) -> Dict[str, float]:
    """Metrics from raw logits (softmax for multiclass, sigmoid for multi-label)."""
    logits = np.asarray(logits)
    if not np.all(np.isfinite(logits)):
        raise NonFiniteOutputError("Non-finite logits passed to metrics.compute")
    return metrics_from_probs(logits_to_probs(logits, task), labels, task, num_classes, per_class)


def headline_accuracy(m: Dict[str, float], task: str) -> float:
    return m[HEADLINE_ACCURACY[task]]


def metric_fn(name: str, task: str, num_classes: int) -> Callable[[np.ndarray, np.ndarray], float]:
    """Fast scalar metric on (probs, labels) for bootstrap loops."""
    def f(probs, labels):
        return metrics_from_probs(probs, labels, task, num_classes, per_class=False)[name]
    return f


# ---------------------------------------------------------------------------
# One-pass evaluation
# ---------------------------------------------------------------------------
@dataclass
class EvalResult:
    logits: np.ndarray
    labels: np.ndarray
    metrics: Dict[str, float] = field(default_factory=dict)


def collect_logits(model: Callable, batches: Iterable[Tuple["object", "object"]],
                   context: str = "") -> Tuple[np.ndarray, np.ndarray]:
    """Run `model` over (x, y) batches once; returns float32 logits and labels on CPU.
    `model` is any callable returning a tensor (a backends.LoadedModel or an nn.Module).
    Raises NonFiniteOutputError on the first batch containing NaN/Inf."""
    import torch
    outs, ys = [], []
    with torch.inference_mode():
        for b, (x, y) in enumerate(batches):
            o = model(x)
            o = o.float() if o.is_floating_point() else o.to(torch.float32)
            if not torch.isfinite(o).all():
                raise NonFiniteOutputError(
                    f"{context}: batch {b} produced {int((~torch.isfinite(o)).sum())} non-finite outputs")
            outs.append(o.detach().cpu().numpy())
            ys.append(y.detach().cpu().numpy() if hasattr(y, "detach") else np.asarray(y))
    if not outs:
        raise RuntimeError(f"{context}: no batches evaluated")
    return np.concatenate(outs), np.concatenate(ys)


def evaluate(model: Callable, batches, task: str, num_classes: int, context: str = "",
             per_class: bool = True) -> EvalResult:
    """Single evaluation pass + single metric computation. Never call inside a timed region."""
    was_training = getattr(model, "training", False)
    if hasattr(model, "eval"):
        model.eval()
    try:
        logits, labels = collect_logits(model, batches, context)
    finally:
        if was_training and hasattr(model, "train"):
            model.train()
    return EvalResult(logits, labels, compute(logits, labels, task, num_classes, per_class))


def prefixed(m: Dict[str, float], prefix: str) -> Dict[str, float]:
    return {f"{prefix}{k}": v for k, v in m.items()}
