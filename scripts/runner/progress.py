"""Time estimates from completed similar jobs, and the progress text."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .jobs import ARCH_COST, Job

Range = Tuple[float, float]


def fmt(s: float) -> str:
    s = max(0, int(s))
    if s < 90:
        return f"{s}s"
    if s < 5400:
        return f"{s / 60:.0f}min"
    return f"{s / 3600:.1f}h" if s < 172800 else f"{s / 86400:.1f}d"


def estimate(job: Job, jobs: List[Job], state) -> Optional[Range]:
    """(low, high) seconds, or None while there is nothing to base an estimate on. Scaled by the amount of
    work; early stopping makes training times vary, hence the margins."""
    done = [(j, float(state.job(j.id).get("duration_s") or 0)) for j in jobs if state.job(j.id)["status"] == "done" and j.id != job.id]
    same = [d / j.size * job.size for j, d in done if j.kind == job.kind and d > 0]
    if same:
        return (0.8 * min(same), 1.3 * max(same))
    k, _, arch = job.kind.partition(":")
    near = [d / j.size * job.size * ARCH_COST.get(arch, 1) / ARCH_COST.get(j.kind.partition(":")[2], 1)
            for j, d in done if j.kind.partition(":")[0] == k and d > 0]
    return (0.5 * min(near), 2.0 * max(near)) if near else None


# Epochs a job runs (low, high). Used to derive a first range for compression jobs from the measured baselines.
EPOCHS = {"cnn_base": (15, 50), "vit_base": (15, 50), "cnn_ft": (12, 52), "cnn_pruning": (10, 13), "cnn_pruning_kd": (14, 75), "cnn_kd": (13, 72),
          "vit_ft": (10, 10), "vit_pruning": (10, 12), "vit_kd": (15, 80)}
# Hours per job, planning assumptions until the first such job has been measured (single A10G-class GPU).
ASSUMED_H = {"smoke": (0.3, 1.0), "preflight": (0.01, 0.05), "variants": (0.05, 0.4), "signatures": (0.01, 0.1), "validate": (2, 8), "efficiency": (15, 90),
             "isolation": (8, 30), "bootstrap": (0.3, 3), "sweep": (0.05, 1), "parity": (0.01, 0.1), "impact": (0.01, 0.1), "figures": (0.01, 0.1),
             "tables": (0.01, 0.1), "stats": (0.01, 0.2), "pretrained": (0.01, 0.1), "data": (0.02, 1.0), "cache": (0.01, 0.3)}


def derived(job: Job, jobs: List[Job], state) -> Optional[Range]:
    """A rough range when no similar job has finished: from baseline training, or a planning assumption."""
    k, _, arch = job.kind.partition(":")
    if k in EPOCHS:
        per = [float(state.job(j.id).get("duration_s") or 0) / j.size * ARCH_COST.get(arch, 1) / ARCH_COST.get(j.kind.partition(":")[2], 1)
               for j in jobs if j.stage in (4, 5) and state.job(j.id)["status"] == "done"]
        per = [x for x in per if x > 0]
        if not per:
            return None
        return 0.8 * min(per) / 50 * EPOCHS[k][0] * job.size, 1.5 * max(per) / 15 * EPOCHS[k][1] * job.size
    if state.d.get("dry_run"):
        return None                      # the assumptions are about the real run
    return tuple(3600 * h for h in ASSUMED_H[k]) if k in ASSUMED_H else None


def remaining(todo: List[Job], jobs: List[Job], state) -> Tuple[Range, List[str], List[str]]:
    """(range), kinds without any basis yet, kinds whose range is only assumed or derived."""
    lo = hi = 0.0
    unknown, rough = set(), set()
    for j in todo:
        e = estimate(j, jobs, state)
        if e is None:
            e = derived(j, jobs, state)
            (rough if e else unknown).add(j.kind.partition(":")[0])
        if e:
            lo, hi = lo + e[0], hi + e[1]
    return (lo, hi), sorted(unknown), sorted(rough)


def last_progress(log: Path) -> str:
    try:
        with open(log, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 65536))
            lines = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return ""
    hits = [x for x in lines if "[progress]" in x]
    t = (hits or [x for x in lines if x.strip()] or [""])[-1]
    return re.sub(r"\s+", " ", t.replace("[progress]", "")).strip()[:200]


def counts(jobs: List[Job], state) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for j in jobs:
        s = state.job(j.id)["status"]
        out[s] = out.get(s, 0) + 1
    return out
