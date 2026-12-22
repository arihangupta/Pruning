"""Small nvidia-smi helpers for the runner. They never import torch, so the runner itself holds no GPU memory."""
from __future__ import annotations

import subprocess
from typing import Dict, List


def _smi(args: List[str], sudo: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run((["sudo", "-n"] if sudo else []) + ["nvidia-smi"] + args, capture_output=True, text=True, timeout=30)


def query() -> Dict[str, str]:
    """{} if there is no NVIDIA GPU."""
    keys = ["name", "driver_version", "uuid", "memory.total", "memory.used", "utilization.gpu", "temperature.gpu", "power.draw", "clocks.sm", "clocks.mem"]
    try:
        r = _smi(["-i", "0", f"--query-gpu={','.join(keys)}", "--format=csv,noheader,nounits"])
        v = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
        return dict(zip(keys, v)) if r.returncode == 0 and len(v) == len(keys) else {}
    except Exception:  # noqa: BLE001
        return {}


def line() -> str:
    q = query()
    if not q:
        return "GPU n/a"
    return f"GPU {q['utilization.gpu']}% {q['temperature.gpu']}C {q['power.draw']}W mem {q['memory.used']}/{q['memory.total']}MB"


def processes() -> List[str]:
    try:
        r = _smi(["-i", "0", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"])
        return [x.strip() for x in r.stdout.splitlines() if x.strip()] if r.returncode == 0 else []
    except Exception:  # noqa: BLE001
        return []


def reset_clocks() -> str:
    """Undo any clock lock. '' if reset (or no GPU), else why not."""
    if not query():
        return ""
    errs = []
    for a in ("-rgc", "-rmc"):
        try:
            r = _smi(["-i", "0", a], sudo=True)
            if r.returncode:
                errs.append(f"{a}: {(r.stdout + r.stderr).strip()[:160]}")
        except Exception as e:  # noqa: BLE001
            errs.append(f"{a}: {e}")
    return "; ".join(errs)
