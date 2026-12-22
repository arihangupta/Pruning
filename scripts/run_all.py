#!/usr/bin/env python3
"""Run the whole experiment unattended: 16 stages, one GPU job at a time, resumable at every point.

    python run_all.py                       start, or continue after any stop, crash or fix
    python run_all.py --status              progress; read-only, safe from another terminal
    python run_all.py --gpu_check           short test of everything GPU-specific; must pass before the full run
    python run_all.py --error_report        write one text file to paste into a chat
    python run_all.py --stop after_job      ask the running run_all.py to stop after the current job (or: --stop now)
    python run_all.py --dry_run             all 16 stages with 2 batches per loop, outputs in *_dryrun folders

A job is one small unit (e.g. ViT-Base pruning at 0.5 on PathMNIST, seed 42). It is 'done' only if it exited with 0
AND its outputs exist, load and contain finite values. Everything is recorded in MEDCOMP_ROOT/run_state.json.
Restarting skips every done job; training continues from its last epoch; benchmarks measure only what is missing.

If code or settings that a finished job depends on changed, nothing is reused or repeated silently: the affected
jobs are listed and you choose --keep_outdated or --redo_outdated (old outputs are moved aside, never deleted).

Exit codes: 0 all done, 1 something failed or is blocked, 3 a decision is needed, 130 stopped on request.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

TEMPORARY = re.compile(r"out of memory|Connection (?:reset|refused|aborted)|timed? ?out|Temporary failure in name resolution|HTTP Error 5\d\d|"
                       r"Remote end closed|IncompleteRead|DataLoader worker .* (?:killed|exited)|Other processes are using the GPU|"
                       r"other processes are using the GPU|Too Many Requests", re.I)
RERUN_WHEN_CODE_CHANGES = {13, 14, 15, 16}      # minutes of analysis from saved results: recomputed, with a message
ALWAYS_RUN = {"preflight"}
UNTRACKED = {1, 2}                              # checks of the machine, not results


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("instead of running")
    g.add_argument("--status", action="store_true")
    g.add_argument("--gpu_check", action="store_true")
    g.add_argument("--error_report", action="store_true")
    g.add_argument("--stop", choices=["after_job", "now"])
    g = ap.add_argument_group("what to run")
    g.add_argument("--dry_run", action="store_true")
    g.add_argument("--from_stage", type=int, metavar="N")
    g.add_argument("--only_stage", type=int, nargs="+", metavar="N")
    g.add_argument("--retry_failed", action="store_true", help="run only jobs that failed or were blocked (a plain restart also retries them)")
    g.add_argument("--seeds", type=int, nargs="+", help="default 42 (or the seeds this run folder was started with)")
    g = ap.add_argument_group("after a code or config change")
    g.add_argument("--keep_outdated", action="store_true", help="accept finished jobs although their code or settings changed")
    g.add_argument("--redo_outdated", nargs="*", metavar="JOB", help="repeat outdated jobs (all, or ids/patterns such as 'vit_kd:*'); the rest are kept")
    g.add_argument("--rerun_invalid", action="store_true", help="repeat finished training jobs whose outputs are missing or damaged")
    return ap.parse_args()


# ---------------------------------------------------------------------------
class Out:
    """Print and append to the runner's log."""

    def __init__(self, path=None):
        self.path = path

    def __call__(self, *lines):
        from runner.state import now
        for x in "\n".join(str(v) for v in lines).split("\n"):
            s = f"[{now()}] {x}"
            try:
                print(s, flush=True)
            except OSError:                 # the terminal or the pipe to `tee` is gone: keep working, the log file stays
                pass
            if self.path:
                with open(self.path, "a") as f:
                    f.write(s + "\n")


def state_path(dry: bool) -> Path:
    from shared import config
    return config.ROOT / ("run_state_dryrun.json" if dry else "run_state.json")


def stop_path(dry: bool) -> Path:
    return state_path(dry).with_suffix(".stop")


def child_env() -> dict:
    from shared import config
    e = dict(os.environ)
    # weights downloaded once, kept in the persistent folder
    e.setdefault("TORCH_HOME", str(config.ROOT / "pretrained" / "torch"))
    e.setdefault("HF_HOME", str(config.ROOT / "pretrained" / "huggingface"))
    e.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    e.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")        # so that CUDA device 0 is nvidia-smi's GPU 0
    e.setdefault("CUDA_VISIBLE_DEVICES", "0")
    e["PYTHONUNBUFFERED"] = "1"
    return e


def _die_with_parent():
    """Linux: the job gets SIGTERM if the runner disappears, so it can never keep the GPU as an orphan."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)
    except Exception:  # noqa: BLE001 - not Linux
        pass


def group_members(pgid: int) -> list:
    out = subprocess.run(["ps", "-eo", "pid,pgid,command"], capture_output=True, text=True).stdout.splitlines()[1:]
    rows = [x.split(None, 2) for x in out]
    return [r for r in rows if len(r) == 3 and r[1] == str(pgid) and ".py" in r[2] and "ython" in r[2]]


def kill_group(pgid: int, grace_s: float) -> None:
    for sig, wait in ((signal.SIGTERM, grace_s), (signal.SIGKILL, 10)):
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, PermissionError):
            return
        t0 = time.time()
        while time.time() - t0 < wait:
            if not group_members(pgid):
                return
            time.sleep(0.2)


def outputs_hash(job, state) -> str:
    """What a finished job delivered, as seen by the jobs that use it."""
    from shared import config
    if job.id == "signatures":
        p = config.RESULTS_ROOT / "efficiency" / "signatures.csv"
        return hashlib.sha1(p.read_bytes()).hexdigest()[:12] if p.exists() else "none"
    return str(state.job(job.id).get("run_id"))


# ---------------------------------------------------------------------------
class Runner:
    def __init__(self, a, jobs, state, out):
        self.a, self.jobs, self.state, self.out = a, jobs, state, out
        self.by = {j.id: j for j in jobs}
        self.t0, self.stop, self.child, self.failed_now = time.time(), None, None, []
        self.heartbeat_s = 15 if a.dry_run else 240
        self._codes = {}

    # ---- code tracking
    def code(self, stage):
        if stage not in self._codes:
            from runner import codetrack
            s = codetrack.stage_symbols(stage)
            self._codes[stage] = (codetrack.fingerprint(s, False), codetrack.fingerprint(s, True), s)
        return self._codes[stage]

    def inputs(self, job):
        """Changes when a job this one uses was repeated or newly succeeded."""
        ids = [d for d in job.deps + job.after if self.state.job(d)["status"] == "done" and self.by[d].stage > 2]
        return hashlib.sha1(json.dumps({d: outputs_hash(self.by[d], self.state) for d in sorted(ids)}).encode()).hexdigest()[:12]

    def outdated(self):
        """[(job, [changed code/config names])] of finished jobs."""
        from runner import codetrack
        out = []
        for j in self.jobs:
            r = self.state.job(j.id)
            if r["status"] != "done" or j.stage in UNTRACKED:
                continue
            c, k, sym = self.code(j.stage)
            if (r.get("code_hash"), r.get("config_hash")) == (c, k) or f"{c}/{k}" in r.get("accepted", []):
                continue
            out.append((j, codetrack.diff(self.state.symbols(r.get("symbols_key")), sym)))
        return out

    def handle_outdated(self) -> bool:
        """True if the run may continue."""
        od = self.outdated()
        auto = [(j, c) for j, c in od if j.stage in RERUN_WHEN_CODE_CHANGES]
        ask = [(j, c) for j, c in od if j.stage not in RERUN_WHEN_CODE_CHANGES]
        for j, c in auto:
            self.out(f"code of {j.id} changed ({', '.join(c[:4])}): the analysis is recomputed from the saved measurements")
            self.state.update(j.id, status="pending")
        if not ask:
            return True
        groups = {}
        for j, c in ask:
            groups.setdefault((j.stage, tuple(c)), []).append(j.id)
        self.out("WARNING: code or settings changed since these jobs finished:")
        for (s, c), ids in sorted(groups.items()):
            self.out(f"  stage {s}: {len(ids)} jobs ({', '.join(ids[:4])}{', ...' if len(ids) > 4 else ''})", f"     changed: {', '.join(c[:12])}{' ...' if len(c) > 12 else ''}")
        if self.a.redo_outdated is None and not self.a.keep_outdated:
            self.out("Nothing was started. Choose one and run again:",
                     "  --keep_outdated            the change does not matter for these results; keep them",
                     "  --redo_outdated            repeat all of them (old outputs are moved to _superseded, not deleted)",
                     "  --redo_outdated 'vit_kd:*' repeat only the matching jobs, keep the others")
            return False
        pats = self.a.redo_outdated
        redo = {j.id for j, _ in ask if pats is not None and (not pats or any(fnmatch.fnmatch(j.id, p) for p in pats))}
        grew = True
        while grew:                                  # models made from a repeated model must be repeated too
            more = {j.id for j in self.jobs if j.stage <= 8 and j.id not in redo and set(j.deps) & redo and self.by[j.id].id != "signatures"
                    and self.state.job(j.id)["status"] == "done"}
            grew = bool(more)
            redo |= more
        for j, _ in ask:
            if j.id not in redo:
                c, k, _s = self.code(j.stage)
                self.state.update(j.id, accepted=self.state.job(j.id).get("accepted", []) + [f"{c}/{k}"])
        for jid in [j.id for j in self.jobs if j.id in redo]:
            self.supersede(self.by[jid])
        self.out(f"kept {len(ask) - len(redo & {j.id for j, _ in ask})} outdated jobs, repeating {len(redo)}" + (f": {', '.join(sorted(redo)[:8])}" if redo else ""))
        return True

    def supersede(self, job):
        """Move a job's outputs aside so that it can be repeated."""
        from shared import config
        ts = time.strftime("%Y%m%d-%H%M%S")
        mv = []
        if job.stage in (4, 5, 6, 7, 8) and job.id != "signatures":
            ds, src = job.model if job.model else job.id.split(":", 2)[1:]
            ids = {src} if job.model else set()
            for p in (config.MODELS_ROOT / ds).glob("*/meta.json"):      # its precision/backend variants
                m = json.loads(p.read_text())
                if m.get("source_model") == src and (m["precision"], m["backend"]) != ("fp32", "torch_eager"):
                    ids.add(p.parent.name)
            mv += [config.MODELS_ROOT / ds / i for i in ids] + [config.RESULTS_ROOT / "bootstrap" / "preds" / ds / f"{i}.npz" for i in ids]
            mv += [config.MODELS_ROOT / ds / "_trainstate" / "resume" / src] if job.model else []
        elif job.id == "validate":
            e = config.RESULTS_ROOT / "efficiency"
            mv += [e / "validation"] + list(e.glob("protocol_validation.*"))
        elif job.id == "efficiency":
            e = config.RESULTS_ROOT / "efficiency"
            mv += [p for p in e.glob("*") if p.name not in ("validation", "signatures.csv") and not p.name.startswith("protocol_validation")]
        elif job.id == "isolation":
            mv += [config.RESULTS_ROOT / "isolation"]
        elif job.id.startswith("bootstrap:"):
            mv += [config.RESULTS_ROOT / "bootstrap" / "preds" / job.id.split(":")[1]]
        n = 0
        for p in mv:
            if p.exists():
                base = config.MODELS_ROOT if config.MODELS_ROOT in p.parents else config.RESULTS_ROOT
                dst = base / "_superseded" / ts / p.relative_to(base)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(p), str(dst))
                n += 1
        self.out(f"  {job.id}: moved {n} outputs to _superseded/{ts}")
        self.state.update(job.id, status="pending", attempts=0)

    # ---- validity of finished jobs
    def revalidate(self) -> bool:
        bad = []
        for j in self.jobs:
            r = self.state.job(j.id)
            if r["status"] == "running":             # the runner died; its job may still hold the GPU
                if r.get("pgid") and group_members(int(r["pgid"])):
                    self.out(f"stopping a leftover process of {j.id}")
                    kill_group(int(r["pgid"]), 30)
                self.state.update(j.id, status="interrupted")
                self.out(f"{j.id} was interrupted; it continues from its last checkpoint")
            elif r["status"] == "done" and j.id not in ALWAYS_RUN:
                ok, why = j.check(False)
                if not ok:
                    bad.append((j, why))
        costly = [(j, w) for j, w in bad if j.model]
        if costly and not self.a.rerun_invalid:
            self.out("WARNING: finished training jobs have missing or damaged outputs:", *[f"  {j.id}: {w}" for j, w in costly[:10]],
                     f"Is the right folder mounted? MEDCOMP_ROOT={os.environ.get('MEDCOMP_ROOT')}. Nothing was started. To train them again: --rerun_invalid")
            return False
        for j, w in bad:
            self.out(f"outputs of {j.id} are not valid any more ({w}); it runs again")
            if j.model:
                self.supersede(j)
            self.state.update(j.id, status="pending")
        return True

    # ---- progress
    def pending(self, sel):
        return [j for j in sel if self.state.job(j.id)["status"] not in ("done", "failed", "blocked")]

    def eta(self, todo, running=None, run_s=0.0) -> str:
        from runner import progress
        if not todo:
            return "time left: 0"
        (lo, hi), unknown, rough = progress.remaining(todo, self.jobs, self.state)
        lo, hi = max(0, lo - run_s), max(0, hi - run_s)
        if unknown:
            return f"time left: estimating (nothing measured yet for: {', '.join(unknown)})"
        f = lambda s: time.strftime("%a %d %b %H:%M", time.localtime(time.time() + s))  # noqa: E731
        note = f" [rough: no such job has finished yet for {', '.join(rough)}]" if rough else ""
        return f"time left: {progress.fmt(lo)} to {progress.fmt(hi)}, finish between {f(lo)} and {f(hi)}{note}"

    def banner(self, what, job, sel, extra=""):
        from runner import progress
        from runner.jobs import STAGE_NAMES
        n = sum(self.state.job(j.id)["status"] == "done" for j in sel)
        todo = self.pending(sel)
        nxt = [j.id for j in todo if j.id != job.id][:3]
        fails = [j.id for j in sel if self.state.job(j.id)["status"] == "failed"]
        self.out(f"---- {what} {job.id} {extra}",
                 f"     stage {job.stage}/16 ({STAGE_NAMES[job.stage]}), job {sel.index(job) + 1}/{len(sel)}, {100 * n / len(sel):.0f}% done, elapsed {progress.fmt(time.time() - self.t0)}",
                 f"     next: {', '.join(nxt) or 'nothing'}", f"     {self.eta(todo)}", f"     failures so far: {len(fails)}{' (' + ', '.join(fails[:5]) + ')' if fails else ''}")

    def heartbeat(self, job, log, t_job, sel):
        from runner import gpu, progress
        from shared import config
        p = progress.last_progress(log)
        self.state.set(heartbeat={"time": time.strftime("%Y-%m-%d %H:%M:%S"), "job": job.id, "progress": p})
        free = shutil.disk_usage(config.ROOT).free / 1e9
        self.out(f"  ... {job.id} running {progress.fmt(time.time() - t_job)} | {p or 'no output yet'} | {gpu.line()} | disk {free:.0f} GB free | "
                 f"{self.eta(self.pending(sel), job, time.time() - t_job)}")

    # ---- running one job
    def execute(self, job, sel) -> tuple:
        """One attempt. (ok, reason, log path)"""
        from shared import artifacts, config
        r = self.state.job(job.id)
        n = int(r.get("attempts", 0)) + 1
        log = config.LOGS_ROOT / "jobs" / f"{job.stage:02d}_{re.sub(r'[^A-Za-z0-9_.+-]+', '_', job.id)}.{n}.log"
        while log.exists():                         # never overwrite an earlier log
            n += 1
            log = log.with_name(re.sub(r"\.\d+\.log$", f".{n}.log", log.name))
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(SCRIPTS / job.cmd[0])] + job.cmd[1:]
        c, k, sym = self.code(job.stage)
        self.state.remember_symbols(f"{c}/{k}", sym)
        t_job = time.time()
        with open(log, "w") as f:
            self.child = subprocess.Popen(cmd, cwd=SCRIPTS, stdout=f, stderr=subprocess.STDOUT, env=child_env(), start_new_session=True,
                                          stdin=subprocess.DEVNULL, preexec_fn=_die_with_parent)
        self.state.update(job.id, status="running", attempts=n, start=time.strftime("%Y-%m-%d %H:%M:%S"), end=None, error=None, command=" ".join(cmd),
                          log=str(log), pgid=self.child.pid, git_commit=artifacts.git_commit(), code_hash=c, config_hash=k, symbols_key=f"{c}/{k}",
                          accepted=[], inputs=self.inputs(job))
        beat = time.time()
        sp = stop_path(self.a.dry_run)
        while self.child.poll() is None:
            time.sleep(0.5)
            if sp.exists() and sp.read_text().strip() == "now":
                self.stop = "now"
            if self.stop == "now":
                self.out(f"stopping {job.id} (it continues from its last checkpoint next time)")
                kill_group(self.child.pid, 60)
                self.child.wait()
                break
            if time.time() - beat >= self.heartbeat_s:
                beat = time.time()
                self.heartbeat(job, log, t_job, sel)
        rc, self.child = self.child.returncode, None
        kill_group(self.state.job(job.id)["pgid"], 10)            # worker processes that outlived a crash
        if job.benchmark:
            from runner import gpu
            err = gpu.reset_clocks()
            if err:
                self.out(f"  note: could not reset the GPU clocks ({err})")
        self.state.update(job.id, duration_s=round(time.time() - t_job, 1), end=time.strftime("%Y-%m-%d %H:%M:%S"), exit_code=rc)
        if self.stop == "now":
            return False, "stopped", log
        if rc != 0:
            why = f"exit code {rc}" + (" (killed by signal; often the system ran out of memory)" if rc == -9 else "")
            last = [x for x in log.read_text(errors="replace").splitlines() if x.strip()][-1:]
            return False, f"{why}: {last[0].strip()[:300] if last else 'no output'}", log
        try:
            ok, why = job.check(True)
        except Exception as e:  # noqa: BLE001
            ok, why = False, f"output check crashed: {e!r}"
        return ok, ("" if ok else f"exit code 0, but the outputs are not valid: {why}"), log

    def run_job(self, job, sel) -> None:
        self.banner("START", job, sel)
        r = self.state.job(job.id)
        if (r["status"] == "interrupted" or r.get("retried")) and r.get("code_hash") and job.stage not in UNTRACKED:
            c, k, _ = self.code(job.stage)
            if (r["code_hash"], r["config_hash"]) != (c, k):
                self.out("  note: code or settings changed since the last attempt; partial results it saved (epochs, measurements) are kept"
                         + (". To measure everything again, move results_v2/efficiency or results_v2/isolation away first" if job.benchmark else ""))
        ok, why, log = self.execute(job, sel)
        tail = "\n".join(log.read_text(errors="replace").splitlines()[-60:])
        if not ok and why != "stopped" and (TEMPORARY.search(tail) or self.state.job(job.id).get("exit_code") == -9):
            self.out(f"  {job.id} failed, probably temporarily ({why}); trying once more")
            time.sleep(1 if self.a.dry_run else 60)
            ok, why, log = self.execute(job, sel)
        if ok:
            self.state.update(job.id, status="done", error=None, run_id=f"{int(time.time())}-{self.state.job(job.id)['attempts']}")
            from runner.progress import fmt
            self.banner("DONE", job, sel, f"in {fmt(self.state.job(job.id)['duration_s'])}")
        elif why == "stopped":
            self.state.update(job.id, status="interrupted")
        else:
            from runner.report import redact, tracebacks
            self.state.update(job.id, status="failed", error=redact(why), traceback=redact(tracebacks(log)))
            self.failed_now.append(job.id)
            self.banner("FAILED", job, sel, f": {why}\n     log: {log}")
            for x in tracebacks(log).splitlines():
                self.out(f"     | {x}")

    # ---- the main loop
    def select(self):
        a = self.a
        s = [j for j in self.jobs if j.id in ALWAYS_RUN or ((a.from_stage is None or j.stage >= a.from_stage) and (not a.only_stage or j.stage in a.only_stage))]
        if a.retry_failed:
            s = [j for j in s if j.id in ALWAYS_RUN or self.state.job(j.id)["status"] in ("failed", "blocked", "interrupted")]
        return s

    def run(self) -> int:
        sel = self.select()
        retry = [j.id for j in sel if self.state.job(j.id)["status"] == "failed"]
        for j in sel:                                # failed and blocked jobs get a new chance; their old log and error stay recorded
            if j.id in self.state.d["jobs"] and (j.id in ALWAYS_RUN or self.state.job(j.id)["status"] in ("failed", "blocked")):
                self.state.update(j.id, status="pending", retried=j.id in retry)
        done = sum(self.state.job(j.id)["status"] == "done" for j in sel)
        self.out(f"{len(sel)} jobs selected, {done} already done and valid (skipped), {len(retry)} failed earlier (retried)")
        sp = stop_path(self.a.dry_run)
        for job in sel:
            if self.stop or (sp.exists() and sp.read_text().strip()):
                self.stop = self.stop or "after_job"
                break
            r = self.state.job(job.id)
            if r["status"] == "done":
                if job.stage < 8 or job.id in ("validate",) or job.id.startswith("variants:") or r.get("inputs") == self.inputs(job):
                    continue
                self.out(f"{job.id}: new inputs since it ran; it runs again (measurements already made are kept)")
                self.state.update(job.id, status="pending")
            if job.id == "smoke" and job.check(False)[0]:
                self.out("smoke test: --gpu_check already passed on this GPU with these versions")
                self.state.update(job.id, status="done", run_id="stamp")
                continue
            bad = [d for d in job.deps if self.state.job(d)["status"] != "done"]
            if bad:
                self.state.update(job.id, status="blocked", blocked_by=bad)
                self.out(f"BLOCKED {job.id}: needs {', '.join(bad[:3])}")
                continue
            if job.after and not job.deps and not any(self.state.job(d)["status"] == "done" for d in job.after):
                self.state.update(job.id, status="blocked", blocked_by=job.after[:3])
                self.out(f"BLOCKED {job.id}: none of its inputs exist")
                continue
            self.run_job(job, sel)
            if job.stage <= 2 and self.state.job(job.id)["status"] == "failed":
                self.out(f"{job.id} failed: nothing else is started until this is fixed")
                break
        return self.summary(sel)

    def summary(self, sel) -> int:
        from runner import progress
        c = progress.counts(sel, self.state)
        self.out("=" * 70, "SUMMARY: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())) + f"; elapsed {progress.fmt(time.time() - self.t0)}")
        me = f"python {SCRIPTS / 'run_all.py'}" + (" --dry_run" if self.a.dry_run else "")
        failed = [j for j in sel if self.state.job(j.id)["status"] == "failed"]
        blocked = [j for j in sel if self.state.job(j.id)["status"] == "blocked"]
        for j in failed:
            r = self.state.job(j.id)
            self.out(f"FAILED {j.id}: {r['error']}", f"   log: {r['log']}", f"   run only this job by hand: {r['command']}")
        if blocked:
            self.out(f"BLOCKED: {', '.join(j.id for j in blocked[:12])}{' ...' if len(blocked) > 12 else ''}")
        if failed or blocked:
            self.out(f"write a report to paste:  {me} --error_report", f"retry after a fix:       {me} --retry_failed", f"or simply continue:      {me}")
        if self.stop:
            self.out(f"stopped on request; continue with: {me}")
            stop_path(self.a.dry_run).unlink() if stop_path(self.a.dry_run).exists() else None
            return 130
        return 1 if failed or blocked else 0


# ---------------------------------------------------------------------------
def show_status(jobs, state, lock, dry) -> int:
    from runner import gpu, progress
    from runner.jobs import STAGE_NAMES
    from shared import config
    active = lock.held_by_other()
    c = progress.counts(jobs, state)
    print(f"run_all.py is {'RUNNING' if active else 'NOT running'}; state {state.path} (updated {state.d.get('updated', 'never')}); seeds {state.d.get('seeds') or config.TRAIN_SEEDS}")
    print(f"{c.get('done', 0)}/{len(jobs)} jobs done ({100 * c.get('done', 0) / len(jobs):.0f}%): " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    for s, name in STAGE_NAMES.items():
        js = [j for j in jobs if j.stage == s]
        k = progress.counts(js, state)
        print(f"  {s:2d} {name:<22} {k.get('done', 0):4d}/{len(js):<4d} " + ", ".join(f"{a} {b}" for a, b in sorted(k.items()) if a != "done"))
    run = [j for j in jobs if state.job(j.id)["status"] == "running"]
    for j in run:
        r = state.job(j.id)
        t = time.time() - time.mktime(time.strptime(r["start"], "%Y-%m-%d %H:%M:%S"))
        print(f"{'running' if active else 'was running when the runner died'}: {j.id} for {progress.fmt(t)}: {progress.last_progress(Path(r['log']))}")
    todo = [j for j in jobs if state.job(j.id)["status"] not in ("done", "failed", "blocked")]
    print("next: " + (", ".join([j.id for j in todo if j not in run][:3]) or "nothing"))
    r = Runner(argparse.Namespace(dry_run=dry), jobs, state, print)
    print(r.eta(todo))
    print(f"{gpu.line()} | disk {shutil.disk_usage(config.ROOT).free / 1e9:.0f} GB free")
    for j in jobs:
        if state.job(j.id)["status"] == "failed":
            print(f"FAILED {j.id}: {state.job(j.id).get('error')}\n   log: {state.job(j.id).get('log')}")
    od = r.outdated()
    if od:
        print(f"note: code or settings changed since {len(od)} finished jobs ran (stages {sorted({j.stage for j, _ in od})})")
    return 0


def main() -> int:
    a = parse_args()
    from runner.state import Lock, State
    if a.seeds:
        os.environ["MEDCOMP_SEEDS"] = " ".join(map(str, a.seeds))
    else:                                       # continue with the seeds this folder was started with
        root = Path(os.environ.get("MEDCOMP_ROOT", SCRIPTS.parent))
        p = root / ("run_state_dryrun.json" if a.dry_run else "run_state.json")
        if p.exists() and "MEDCOMP_SEEDS" not in os.environ:
            s = json.loads(p.read_text()).get("seeds")
            if s:
                os.environ["MEDCOMP_SEEDS"] = " ".join(map(str, s))
    from shared import config
    if a.gpu_check:
        return subprocess.call([sys.executable, str(SCRIPTS / "runner" / "gpu_check.py")] + (["--dry_run"] if a.dry_run else []), env=child_env(), cwd=SCRIPTS)
    if a.stop:
        if not Lock(state_path(a.dry_run).with_suffix(".lock")).held_by_other():
            print("run_all.py is not running; nothing to stop")
            return 0
        stop_path(a.dry_run).write_text(a.stop)
        print("asked run_all.py to stop " + ("now (the current job is resumed later from its last checkpoint)" if a.stop == "now" else "after the current job"))
        return 0
    from runner import gpu, jobs as jobs_mod
    if a.dry_run:
        config.enable_dry_run()
    jobs = jobs_mod.build(config.TRAIN_SEEDS, a.dry_run, bool(gpu.query()))
    lock = Lock(state_path(a.dry_run).with_suffix(".lock"))
    if a.status or a.error_report:
        state = State(state_path(a.dry_run), read_only=True)
        if a.status:
            return show_status(jobs, state, lock, a.dry_run)
        from runner import report
        p = report.build(jobs, state, config.ROOT / "error_report.txt", a.dry_run)
        print(p.read_text())
        print(f"(saved as {p}; passwords, tokens and keys were removed, but please skim it before pasting)")
        return 0

    if not a.dry_run and "MEDCOMP_ROOT" not in os.environ:
        print("Set MEDCOMP_ROOT to a persistent folder outside the code folder first, e.g. export MEDCOMP_ROOT=$HOME/medcomp")
        return 1
    if not lock.acquire():
        print("another run_all.py is already running for this folder (see --status)")
        return 1
    stop_path(a.dry_run).unlink() if stop_path(a.dry_run).exists() else None
    config.LOGS_ROOT.mkdir(parents=True, exist_ok=True)
    out = Out(config.LOGS_ROOT / "run_all.log")
    state = State(state_path(a.dry_run))
    state.set(seeds=config.TRAIN_SEEDS, dry_run=a.dry_run)
    r = Runner(a, jobs, state, out)

    def on_signal(sig, _):
        r.stop = "now"
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, on_signal)
    out("=" * 70, f"run_all.py {' '.join(sys.argv[1:])} | root {config.ROOT} | seeds {config.TRAIN_SEEDS}")
    if not r.revalidate() or not r.handle_outdated():
        return 3
    return r.run()


if __name__ == "__main__":
    sys.exit(main())
