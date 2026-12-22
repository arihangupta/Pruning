"""--error_report: one short text file to paste into a chat. Secrets are removed."""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
from pathlib import Path

from shared import artifacts, config
from . import gpu
from .jobs import STAGE_NAMES
from .state import now

_SECRET_NAME = r"[A-Za-z0-9_\-]*(?:passw(?:or)?d|passwd|secret|token|api[_\-]?key|access[_\-]?key|private[_\-]?key|credential|auth)[A-Za-z0-9_\-]*"
_RULES = [
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.S), "[REMOVED PRIVATE KEY]"),
    (re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"), "[REMOVED]"),
    (re.compile(r"\b(?:hf_|ghp_|gho_|ghs_|ghu_|github_pat_|sk-|glpat-|xox[baprs]-|pypi-)[A-Za-z0-9_\-]{10,}"), "[REMOVED]"),
    (re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]*"), "[REMOVED]"),
    (re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=\-]{8,}"), r"\1 [REMOVED]"),
    (re.compile(r"(?i)([a-z][a-z0-9+.\-]*://)[^/\s:@]+:[^/\s@]+@"), r"\1[REMOVED]@"),
    (re.compile(r"(?i)([?&](?:X-Amz-[A-Za-z\-]+|sig|signature|token|key)=)[^&\s\"']+"), r"\1[REMOVED]"),
    (re.compile(r"(?i)([\"']?\b" + _SECRET_NAME + r"[\"']?\s*[=:]\s*)(\"[^\"\n]*\"|'[^'\n]*'|[^\s,;}\]]+)"), r"\1[REMOVED]"),
    (re.compile(r"(?i)(--" + _SECRET_NAME + r"\s+)(\S+)"), r"\1[REMOVED]"),
    (re.compile(r"[\w.+\-]+@[\w\-]+\.[\w.\-]+"), "[REMOVED EMAIL]"),
]


def redact(text: str) -> str:
    # values of secret-looking environment variables, wherever they appear
    for k, v in os.environ.items():
        if v and len(v) >= 8 and re.fullmatch(_SECRET_NAME, k, re.I):
            text = text.replace(v, "[REMOVED]")
    for rx, sub in _RULES:
        text = rx.sub(sub, text)
    return text


def tail(path, n: int) -> list:
    try:
        return Path(path).read_text(errors="replace").splitlines()[-n:]
    except OSError as e:
        return [f"(log not readable: {e})"]


def tracebacks(path) -> str:
    """The last traceback in a log, complete, including chained ones ('During handling of ...')."""
    try:
        L = Path(path).read_text(errors="replace").splitlines()
    except (OSError, TypeError):
        return ""
    starts = [i for i, x in enumerate(L) if x.strip().startswith("Traceback (most recent call last)")]
    if not starts:
        return ""
    i = starts[-1]
    for prev in reversed(starts[:-1]):               # join chained exceptions
        if any("another exception occurred" in x or "direct cause of the following" in x for x in L[prev:i]):
            i = prev
        else:
            break
    ind = len(L[starts[-1]]) - len(L[starts[-1]].lstrip())
    end = starts[-1] + 1
    while end < len(L) and (not L[end].strip() or L[end][:ind + 1].strip() == ""):
        end += 1
    out = L[i:min(len(L), end + 12)]                # the exception line and the start of a long message
    return "\n".join(out if len(out) <= 220 else out[:60] + [f"... {len(out) - 200} lines left out ..."] + out[-140:])


def system() -> list:
    from .preflight import package_versions
    q = gpu.query()
    v = {k: x for k, x in package_versions().items() if x}
    L = [f"time {now()} | python {platform.python_version()} | {platform.platform()}",
         "GPU: " + (", ".join(f"{k}={x}" for k, x in q.items() if k != "uuid") if q else "none found by nvidia-smi"),
         "packages: " + ", ".join(f"{k} {x}" for k, x in v.items())]
    try:
        L.append(f"disk free at MEDCOMP_ROOT: {shutil.disk_usage(config.ROOT).free / 1e9:.0f} GB")
        import psutil
        m = psutil.virtual_memory()
        L.append(f"memory: {m.available / 1e9:.1f} of {m.total / 1e9:.1f} GB free; {os.cpu_count()} CPU threads")
    except Exception as e:  # noqa: BLE001
        L.append(f"(disk/memory: {e})")
    if gpu.processes():
        L.append(f"GPU processes: {gpu.processes()}")
    return L


def build(jobs, state, out: Path, dry_run: bool) -> Path:
    by = {j.id: j for j in jobs}
    st = {j.id: state.job(j.id) for j in jobs}
    failed = sorted((i for i in st if st[i]["status"] == "failed"), key=lambda i: str(st[i].get("end")))
    L = ["MEDCOMP ERROR REPORT", "=" * 60, f"code: {artifacts.git_commit()}", *system(),
         f"paths: ROOT={config.ROOT} DATA={config.DATA_ROOT} MODELS={config.MODELS_ROOT} RESULTS={config.RESULTS_ROOT}",
         f"seeds {state.d.get('seeds')} | dry_run {dry_run}", "", "JOBS BY STAGE"]
    for s, name in STAGE_NAMES.items():
        ids = [j.id for j in jobs if j.stage == s]
        c = {}
        for i in ids:
            c[st[i]["status"]] = c.get(st[i]["status"], 0) + 1
        L.append(f"  {s:2d} {name:<22} " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    blocked = [i for i in st if st[i]["status"] == "blocked"]
    if blocked:
        L.append("blocked: " + ", ".join(f"{i} (needs {st[i].get('blocked_by')})" for i in blocked[:15]) + (f" and {len(blocked) - 15} more" if len(blocked) > 15 else ""))
    seen = set()
    for n, i in enumerate(failed):
        r = st[i]
        tb = tracebacks(r.get("log"))
        sig = (by[i].stage, (tb or str(r.get("error"))).strip().splitlines()[-1][:120] if (tb or r.get("error")) else "")
        if n >= 3 or sig in seen:
            L.append(f"\nALSO FAILED (details {'as above' if sig in seen else 'left out'}): {i}: {str(r.get('error'))[:200]}")
            continue
        seen.add(sig)
        L += ["", "=" * 60, f"FAILED JOB {i} (stage {by[i].stage}: {STAGE_NAMES[by[i].stage]})", f"reason: {r.get('error')}",
              f"attempts {r.get('attempts')}, start {r.get('start')}, end {r.get('end')}, code at that time {r.get('git_commit')}, "
              f"code hash {r.get('code_hash')}, config hash {r.get('config_hash')}",
              f"command: {r.get('command')}", f"log: {r.get('log')}", "", "FULL TRACEBACK", tb or "(no Python traceback in the log)", "", "LAST 100 LOG LINES"]
        L += tail(r["log"], 100) if r.get("log") else ["(no log)"]
        keys = sorted(k[7:] for k in state.symbols(r.get("symbols_key")) if k.startswith("config:"))
        L += ["", "CONFIG USED BY THIS STAGE"]
        for k in keys:
            L.append(f"  {k} = {str(json.dumps(getattr(config, k, None), default=str))[:300]}")
    gc = config.ROOT / "gpu_check" / "report.txt"
    if gc.exists() and ("FAIL" in gc.read_text(errors="replace")) and not failed:
        L += ["", "=" * 60, "LAST GPU CHECK", *tail(gc, 400)]
    elif not failed:
        L += ["", "No failed job is recorded.", "Last lines of the runner log:", *tail(config.LOGS_ROOT / "run_all.log", 40)]
    out.write_text(redact("\n".join(L)) + "\n")
    return out
