"""run_state.json: one record per job, rewritten atomically on every change."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, Optional


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class State:
    """status: pending | running | done | failed | interrupted | blocked (blocked is recomputed on every run)."""

    def __init__(self, path: Path, read_only: bool = False):
        self.path, self.read_only = Path(path), read_only
        self.d = {"schema": 1, "created": now(), "jobs": {}, "symbols": {}}
        if self.path.exists():
            self.d = json.loads(self.path.read_text())     # atomic writes: a broken file is a real problem, so raise

    def job(self, jid: str) -> Dict[str, object]:
        return self.d["jobs"].get(jid, {"status": "pending", "attempts": 0})

    def update(self, jid: str, **kw) -> None:
        self.d["jobs"].setdefault(jid, {"status": "pending", "attempts": 0}).update(kw)
        self.save()

    def set(self, **kw) -> None:
        self.d.update(kw)
        self.save()

    def save(self) -> None:
        if self.read_only:
            raise RuntimeError("read-only state")
        self.d["updated"] = now()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(self.path, json.dumps(self.d, indent=1, default=str))

    def remember_symbols(self, key: str, symbols: Dict[str, str]) -> None:
        self.d["symbols"].setdefault(key, symbols)

    def symbols(self, key: Optional[str]) -> Dict[str, str]:
        return self.d["symbols"].get(key or "", {})


class Lock:
    """Only one runner per run folder. The OS releases it when the runner dies, however it dies."""

    def __init__(self, path: Path):
        self.path, self.f = Path(path), None

    def acquire(self) -> bool:
        import fcntl
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "a+")
        try:
            fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.f.close()
            self.f = None
            return False
        self.f.truncate(0)
        self.f.write(str(os.getpid()))
        self.f.flush()
        return True

    def held_by_other(self) -> bool:
        """For --status: is a runner active? Does not disturb it."""
        import fcntl
        if not self.path.exists():
            return False
        with open(self.path, "r") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
                fcntl.flock(f, fcntl.LOCK_UN)
                return False
            except OSError:
                return True
