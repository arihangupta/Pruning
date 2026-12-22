"""Statistics used across the analysis.

- describe(): mean, SD, 95% t-interval, median, IQR, coefficient of variation.
- welch_t() + holm(): efficiency/energy comparisons across repeats (replaces the legacy
  median-bootstrap over 3 repeats and the Wilcoxon test on n=3, which cannot reach p<0.25).
- bootstrap_ci(): percentile CI for one model's metric over test-set resamples.
- paired_bootstrap(): CI and p-value for a metric DIFFERENCE between two models evaluated on
  the same test images, using the SAME resampled indices for both models.
- delong_paired(): paired DeLong test for two correlated binary AUCs (used per class / label).
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence

import numpy as np
from scipy import stats as sps

from . import config


# ---------------------------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------------------------
def describe(x: Sequence[float], ci: float = config.CI_LEVEL) -> Dict[str, float]:
    a = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    n = a.size
    out = {"n": n, "mean": np.nan, "sd": np.nan, "ci_low": np.nan, "ci_high": np.nan,
           "median": np.nan, "q1": np.nan, "q3": np.nan, "iqr": np.nan, "cv": np.nan}
    if n == 0:
        return out
    out["mean"] = float(a.mean())
    out["median"] = float(np.median(a))
    out["q1"], out["q3"] = (float(v) for v in np.percentile(a, [25, 75]))
    out["iqr"] = out["q3"] - out["q1"]
    if n >= 2:
        sd = float(a.std(ddof=1))
        out["sd"] = sd
        half = sps.t.ppf(0.5 + ci / 2, df=n - 1) * sd / np.sqrt(n)
        out["ci_low"], out["ci_high"] = out["mean"] - half, out["mean"] + half
        out["cv"] = sd / out["mean"] if out["mean"] != 0 else np.nan
    return out


def describe_prefixed(x, prefix: str, ci: float = config.CI_LEVEL) -> Dict[str, float]:
    return {f"{prefix}_{k}": v for k, v in describe(x, ci).items()}


# ---------------------------------------------------------------------------
# Hypothesis tests for repeat-level measurements
# ---------------------------------------------------------------------------
def welch_t(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    a = np.asarray(a, float); b = np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return {"t": np.nan, "df": np.nan, "p": np.nan, "diff_mean": np.nan}
    r = sps.ttest_ind(a, b, equal_var=False)
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    df = (va + vb) ** 2 / (va ** 2 / (a.size - 1) + vb ** 2 / (b.size - 1)) if (va + vb) > 0 else np.nan
    return {"t": float(r.statistic), "df": float(df), "p": float(r.pvalue), "diff_mean": float(a.mean() - b.mean())}


def holm(pvalues: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (NaNs are left as NaN and not counted)."""
    p = np.asarray(pvalues, float)
    out = np.full_like(p, np.nan)
    idx = np.where(np.isfinite(p))[0]
    m = idx.size
    if m == 0:
        return out
    order = idx[np.argsort(p[idx])]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


# ---------------------------------------------------------------------------
# Bootstrap over test examples
# ---------------------------------------------------------------------------
def bootstrap_indices(n: int, n_boot: int = config.N_BOOTSTRAP, seed: int = config.EVAL_SEED,
                      strata: Optional[np.ndarray] = None) -> np.ndarray:
    """(n_boot, n) resample indices. Generate ONCE and reuse for every model on a dataset so
    that all comparisons are paired. Optional stratification keeps class counts fixed."""
    rng = np.random.default_rng(seed)
    if strata is None:
        return rng.integers(0, n, size=(n_boot, n))
    out = np.empty((n_boot, n), dtype=np.int64)
    pos = 0
    for s in np.unique(strata):
        members = np.where(strata == s)[0]
        out[:, pos:pos + members.size] = members[rng.integers(0, members.size, size=(n_boot, members.size))]
        pos += members.size
    return out


def bootstrap_ci(metric: Callable[[np.ndarray, np.ndarray], float], probs: np.ndarray, labels: np.ndarray,
                 indices: np.ndarray, ci: float = config.CI_LEVEL) -> Dict[str, float]:
    point = metric(probs, labels)
    vals = np.array([metric(probs[i], labels[i]) for i in indices])
    lo, hi = np.nanpercentile(vals, [50 * (1 - ci), 50 * (1 + ci)])
    return {"point": float(point), "ci_low": float(lo), "ci_high": float(hi),
            "se": float(np.nanstd(vals, ddof=1)), "n_boot": int(np.isfinite(vals).sum())}


def paired_bootstrap(metric: Callable[[np.ndarray, np.ndarray], float], probs_a: np.ndarray,
                     probs_b: np.ndarray, labels: np.ndarray, indices: np.ndarray,
                     ci: float = config.CI_LEVEL) -> Dict[str, float]:
    """Difference metric(a) - metric(b) on the same images and the same resamples.
    p-value: two-sided, from the bootstrap distribution of the difference
    (2 * min(P(d <= 0), P(d >= 0)), floored at 1/n_boot)."""
    if len(probs_a) != len(probs_b) or len(probs_a) != len(labels):
        raise ValueError("paired_bootstrap needs predictions for the same test images in the same order")
    point = metric(probs_a, labels) - metric(probs_b, labels)
    d = np.array([metric(probs_a[i], labels[i]) - metric(probs_b[i], labels[i]) for i in indices])
    d = d[np.isfinite(d)]
    lo, hi = np.percentile(d, [50 * (1 - ci), 50 * (1 + ci)])
    p = 2 * min(np.mean(d <= 0), np.mean(d >= 0))
    return {"diff": float(point), "ci_low": float(lo), "ci_high": float(hi),
            "p": float(max(min(p, 1.0), 1.0 / max(d.size, 1))), "n_boot": int(d.size)}


# ---------------------------------------------------------------------------
# DeLong (paired, binary)
# ---------------------------------------------------------------------------
def _midrank(x):
    return sps.rankdata(x)


def delong_paired(y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray) -> Dict[str, float]:
    """Paired DeLong test for AUC(a) - AUC(b) on the same binary labels (fast midrank version,
    Sun & Xu 2014)."""
    y = np.asarray(y).astype(bool)
    m, n = int(y.sum()), int((~y).sum())
    if m == 0 or n == 0:
        return {"auc_a": np.nan, "auc_b": np.nan, "diff": np.nan, "z": np.nan, "p": np.nan}
    order = np.concatenate([np.where(y)[0], np.where(~y)[0]])
    preds = np.vstack([np.asarray(s_a)[order], np.asarray(s_b)[order]])
    k = 2
    tx = np.array([_midrank(p[:m]) for p in preds])
    ty = np.array([_midrank(p[m:]) for p in preds])
    tz = np.array([_midrank(p) for p in preds])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    diff = aucs[0] - aucs[1]
    z = diff / np.sqrt(var) if var > 0 else np.nan
    p = 2 * sps.norm.sf(abs(z)) if np.isfinite(z) else np.nan
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "diff": float(diff), "z": float(z), "p": float(p)}
