"""Prediction-level evaluation with bootstrap CIs (review Section 4), used by bootstrap_eval.py and
quantization_sweep.py.

* Predictions come from each artifact's ACTUAL backend and precision (shared.backends; INT8 from the
  real TensorRT / torch_cpu INT8 model), metrics from shared.metrics; non-finite outputs raise.
  Evaluation is never timed.
* Each model runs in its own spawned subprocess, so an OOM kill (ChestMNIST / full PathMNIST) takes out
  only that model; on a kill it retries with half the resamples. Per-model results are cached in
  preds/<dataset>/<model_id>.npz, so reruns resume.
* Pairing: resample b uses np.random.default_rng([seed, b]) over the test set, so resample b is the
  same set of images for every model on a dataset (no stored index matrix). Models retried with fewer
  resamples are compared on the first min(n_a, n_b) resamples.
* Paired differences vs each model's own references (artifacts.references: its baseline; for KD
  students also the student-architecture baseline; for precision variants their fp32 source).
  Holm correction per dataset x metric. Optional paired DeLong per class (OvR) / per label.
* Across TRAIN_SEEDS: mean +- SD across seeds of every point estimate and paired difference.
"""
from __future__ import annotations

import multiprocessing as mp
import re
import traceback
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from . import config

BOOT_METRICS = {"multiclass": ["auc_macro", "auc_weighted", "accuracy", "f1_macro"],
                "multilabel": ["auc_macro", "label_acc", "f1_macro"]}
MAX_RETRIES = 2
SEED_RE = re.compile(r"__s\d+$")


def resample(n: int, b: int, seed: int = config.EVAL_SEED) -> np.ndarray:
    return np.random.default_rng([seed, b]).integers(0, n, size=n)


def boot_matrix(probs, labels, task, num_classes, n_boot, seed=config.EVAL_SEED) -> np.ndarray:
    from .metrics import metrics_from_probs
    names = BOOT_METRICS[task]
    out = np.full((n_boot, len(names)), np.nan)
    for b in range(n_boot):
        i = resample(len(labels), b, seed)
        m = metrics_from_probs(probs[i], labels[i], task, num_classes, per_class=False)
        out[b] = [m[k] for k in names]
    return out


def _worker(artifact_dir: str, n_boot: int, out_path: str, max_batches, dry_run, q):
    try:
        if dry_run:   # spawned children re-import config; re-apply the dry-run redirection
            config.enable_dry_run()
        from . import backends, data, metrics
        res, lm = backends.evaluate_artifact(artifact_dir, "test", max_batches=max_batches)
        di = data.info(lm.meta["dataset"])
        probs = metrics.logits_to_probs(res.logits, di.task)
        mat = boot_matrix(probs, res.labels, di.task, di.num_classes, n_boot)
        tmp = Path(out_path).with_name(f".{Path(out_path).stem}.tmp.npz")     # an existing file means "done": never leave half of one
        np.savez_compressed(tmp, probs=probs.astype(np.float32), labels=res.labels, boot=mat,
                            names=np.array(BOOT_METRICS[di.task]),
                            point=np.array([res.metrics[k] for k in BOOT_METRICS[di.task]]))
        tmp.replace(out_path)
        q.put(("ok", lm.model_id))
    except Exception:  # noqa: BLE001 - reported to the driver
        q.put(("error", traceback.format_exc()))


def run_isolated(artifact_dir: Path, out_path: Path, n_boot=config.N_BOOTSTRAP, max_batches=None):
    ctx = mp.get_context("spawn")
    attempt = n_boot
    for _ in range(MAX_RETRIES + 1):
        q = ctx.Queue()
        p = ctx.Process(target=_worker, args=(str(artifact_dir), attempt, str(out_path), max_batches,
                                              max_batches is not None, q))
        p.start()
        p.join()
        if p.exitcode == 0 and not q.empty():
            status, msg = q.get()
            if status == "ok":
                return {"status": "ok", "n_boot": attempt}
            return {"status": "error", "error": msg.strip().splitlines()[-1], "n_boot": attempt}
        print(f"  subprocess killed (exit {p.exitcode}) at n_boot={attempt}")
        attempt //= 2
        if attempt < 100:
            break
    return {"status": "killed", "n_boot": attempt}


def preds_path(out_dir: Path, dataset: str, model_id: str) -> Path:
    """Model ids repeat across datasets, so the cache is keyed by dataset too."""
    return out_dir / "preds" / dataset / f"{model_id}.npz"


def ensure_preds(metas, out_dir: Path, n_boot, max_batches, status_csv: Optional[Path] = None):
    status = []
    for m in metas:
        f = preds_path(out_dir, m["dataset"], m["model_id"])
        f.parent.mkdir(parents=True, exist_ok=True)
        if f.exists():
            continue
        print(f"[bootstrap] {m['model_id']}", flush=True)
        r = run_isolated(Path(m["_dir"]), f, n_boot, max_batches)
        status.append({"model_id": m["model_id"], **r})
        if r["status"] != "ok":
            print(f"  FAILED {m['model_id']}: {r}")
    if status and status_csv is not None:
        pd.DataFrame(status).to_csv(status_csv, mode="a", header=not status_csv.exists(), index=False)


def _ci(v, ci=config.CI_LEVEL):
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan, np.nan
    lo, hi = np.percentile(v, [50 * (1 - ci), 50 * (1 + ci)])
    return float(lo), float(hi)


def paired(z, zr, metric_names=None) -> List[dict]:
    """Paired bootstrap differences z - zr for each metric (same resamples)."""
    if not np.array_equal(z["labels"], zr["labels"]):
        raise RuntimeError("test labels differ; cannot pair")
    n = min(z["boot"].shape[0], zr["boot"].shape[0])
    out = []
    for j, name in enumerate(z["names"]):
        if metric_names and str(name) not in metric_names:
            continue
        d = z["boot"][:n, j] - zr["boot"][:n, j]
        d = d[np.isfinite(d)]
        lo, hi = _ci(d)
        p = 2 * min(np.mean(d <= 0), np.mean(d >= 0)) if d.size else np.nan
        out.append({"metric": str(name), "diff": float(z["point"][j] - zr["point"][j]), "ci_low": lo, "ci_high": hi,
                    "p_boot": float(max(min(p, 1.0), 1.0 / max(d.size, 1))) if d.size else np.nan, "n_boot": int(d.size)})
    return out


def delong_rows(z, zr, task) -> List[dict]:
    from .stats import delong_paired
    y, pa, pb = z["labels"], z["probs"], zr["probs"]
    rows = []
    for c in range(pa.shape[1]):
        yc = (y == c) if task == "multiclass" else y[:, c]
        r = delong_paired(yc, pa[:, c], pb[:, c])
        rows.append({"class": c, **{f"delong_{k}": v for k, v in r.items()}})
    return rows


def evaluate_all(metas, out_dir: Path, ds: str, n_boot=config.N_BOOTSTRAP, max_batches=None, delong=False):
    from . import artifacts, data, stats
    ensure_preds(metas, out_dir, n_boot, max_batches, out_dir / f"{ds}_status.csv")
    by_id = {m["model_id"]: m for m in metas}
    for m in artifacts.list_metas(ds):            # references may lie outside the requested subset
        by_id.setdefault(m["model_id"], m)
    loaded = {}

    def get(mid):
        if mid not in loaded:
            f = preds_path(out_dir, ds, mid)
            if not f.exists() and mid in by_id:
                ensure_preds([by_id[mid]], out_dir, n_boot, max_batches, out_dir / f"{ds}_status.csv")
            loaded[mid] = np.load(f) if f.exists() else None
        return loaded[mid]

    task = data.info(ds).task
    ci_rows, pair_rows, dl_rows = [], [], []
    for m in metas:
        z = get(m["model_id"])
        if z is None:
            continue
        common = {"dataset": ds, "model_id": m["model_id"], "group_id": SEED_RE.sub("", m["model_id"]),
                  "source_arch": m["source_arch"], "method_chain": m["method_chain"], "precision": m["precision"],
                  "backend": m["backend"], "seed": m["seed"]}
        for j, name in enumerate(z["names"]):
            lo, hi = _ci(z["boot"][:, j])
            ci_rows.append({**common, "metric": str(name), "point": float(z["point"][j]), "ci_low": lo, "ci_high": hi,
                            "n_boot": int(z["boot"].shape[0])})
        for kind, ref in artifacts.references(m):
            zr = get(ref)
            if zr is None:
                continue
            for r in paired(z, zr):
                pair_rows.append({**common, "reference": ref, "reference_kind": kind, **r})
            if delong:
                for r in delong_rows(z, zr, task):
                    dl_rows.append({**common, "reference": ref, "reference_kind": kind, **r})
    ci, pairs, dl = pd.DataFrame(ci_rows), pd.DataFrame(pair_rows), pd.DataFrame(dl_rows)
    if not pairs.empty:
        pairs["p_holm"] = np.nan
        for _, idx in pairs.groupby("metric").groups.items():
            pairs.loc[idx, "p_holm"] = stats.holm(pairs.loc[idx, "p_boot"].values)
    if not dl.empty:
        dl["p_holm"] = stats.holm(dl["delong_p"].values)
    seeds = across_seeds(ci, pairs)
    return ci, pairs, dl, seeds


def across_seeds(ci: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Mean +- SD across TRAIN_SEEDS of point estimates and paired differences (rows with >1 seed)."""
    rows = []
    for df, val, kind in ((ci, "point", "estimate"), (pairs, "diff", "paired_diff")):
        if df.empty:
            continue
        keys = ["group_id", "metric"] + (["reference_kind"] if kind == "paired_diff" else [])
        for key, g in df.groupby(keys):
            if g["seed"].nunique() < 2:
                continue
            rows.append({**dict(zip(keys, key)), "kind": kind, "n_seeds": int(g["seed"].nunique()),
                         "mean": float(g[val].mean()), "sd": float(g[val].std(ddof=1)),
                         "seeds": ",".join(str(s) for s in sorted(g["seed"].unique()))})
    return pd.DataFrame(rows)
