"""The runner with small fake jobs: skipping, retry, blocking, resume, validation, outdated code, locking. Plus the real job graph."""
import argparse
import json
import os
import subprocess
import sys
import textwrap
import time

import pytest

import run_all
from runner import codetrack, gpu, gpu_check, jobs as J, progress, storage
from runner.state import Lock, State
from shared import config


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "RESULTS_ROOT", tmp_path / "results")
    monkeypatch.setattr(config, "MODELS_ROOT", tmp_path / "models")
    monkeypatch.setattr(config, "LOGS_ROOT", tmp_path / "results" / "logs")
    monkeypatch.setattr(run_all.time, "sleep", lambda s, _r=time.sleep: _r(min(s, 0.05)))
    codes = {"default": ("c", "k", {"m:f": "1"})}
    monkeypatch.setattr(run_all.Runner, "code", lambda self, stage: codes.get(stage, codes["default"]))
    (tmp_path / "results").mkdir()
    return tmp_path, codes


def job(tmp, jid, stage, body, deps=(), after=(), valid=None, **kw):
    s = tmp / f"{jid.replace(':', '_')}.py"
    s.write_text(textwrap.dedent(f"""
        import sys, pathlib
        root = pathlib.Path({str(tmp)!r})
        with open(root / "ran.txt", "a") as f: f.write({jid!r} + "\\n")
    """) + textwrap.dedent(body))
    out = tmp / f"{jid.replace(':', '_')}.out"
    check = valid or (lambda deep: (out.exists(), "" if out.exists() else f"{out.name} is missing"))
    return J.Job(jid, stage, [str(s)], jid.split(":")[0], deps=list(deps), after=list(after), check=check, **kw)


def ok(jid):
    return f"(root / '{jid.replace(':', '_')}.out').write_text('x')"


def go(tmp, js, **a):
    args = argparse.Namespace(**{**dict(dry_run=True, from_stage=None, only_stage=None, retry_failed=False, keep_outdated=False, redo_outdated=None, rerun_invalid=False), **a})
    st = State(tmp / "run_state.json")
    r = run_all.Runner(args, js, st, run_all.Out())
    ran = tmp / "ran.txt"
    if ran.exists():
        ran.unlink()
    rc = 3 if not (r.revalidate() and r.handle_outdated()) else r.run()
    return rc, ran.read_text().split() if ran.exists() else [], State(tmp / "run_state.json")


def test_benchmark_failure_does_not_repeat_training(env):
    tmp, _ = env
    bench = "import os\nif not (root / 'fixed').exists(): raise RuntimeError('bench broke')\n" + ok("bench")
    js = lambda: [job(tmp, "train", 4, ok("train")), job(tmp, "prune", 6, ok("prune"), ["train"]), job(tmp, "bench", 10, bench, ["prune"]),  # noqa: E731
                  job(tmp, "parity", 14, ok("parity"), ["bench"]), job(tmp, "boot", 12, ok("boot"), after=["prune"])]
    rc, ran, st = go(tmp, js())
    assert rc == 1 and ran == ["train", "prune", "bench", "boot"]            # the independent job still ran
    assert st.job("bench")["status"] == "failed" and "RuntimeError: bench broke" in st.job("bench")["traceback"]
    assert st.job("parity")["status"] == "blocked"
    (tmp / "fixed").touch()
    rc, ran, st = go(tmp, js())
    assert rc == 0 and ran == ["bench", "parity"]                             # nothing else was repeated
    assert go(tmp, js())[:2] == (0, [])


def test_optional_input_failing_does_not_block(env):
    """Regression: isolation needs the models; a failed efficiency benchmark must not stop it."""
    tmp, _ = env
    js = [job(tmp, "sig", 8, ok("sig")), job(tmp, "eff", 10, "raise ValueError", ["sig"]), job(tmp, "iso", 11, ok("iso"), ["sig"], after=["eff"]),
          job(tmp, "only_after", 16, ok("only_after"), after=["eff"])]
    _, ran, st = go(tmp, js)
    assert ran == ["sig", "eff", "iso"] and st.job("only_after")["status"] == "blocked"


def test_retry_failed_runs_only_failed_and_blocked(env):
    tmp, _ = env
    js = [job(tmp, "a", 4, "raise ValueError"), job(tmp, "b", 5, ok("b")), job(tmp, "c", 6, ok("c"), ["a"])]
    go(tmp, js)
    js[0] = job(tmp, "a", 4, ok("a"))
    (tmp / "b.out").touch()
    assert go(tmp, js, retry_failed=True)[1] == ["a", "c"]


@pytest.mark.parametrize("msg,n", [("CUDA out of memory. Tried to allocate", 2), ("shape mismatch", 1)])
def test_only_temporary_failures_are_retried_once(env, msg, n):
    tmp, _ = env
    rc, ran, st = go(tmp, [job(tmp, "a", 4, f"raise RuntimeError({msg!r})")])
    assert rc == 1 and len(ran) == n and st.job("a")["attempts"] == n


def test_exit_zero_without_valid_outputs_is_a_failure(env):
    tmp, _ = env
    rc, _, st = go(tmp, [job(tmp, "a", 4, "print('done')")])
    assert rc == 1 and "not valid" in st.job("a")["error"]


def test_code_change_asks_first_then_keep_or_redo(env):
    tmp, codes = env
    js = [job(tmp, "train", 4, ok("train")), job(tmp, "bench", 10, ok("bench"), ["train"]), job(tmp, "fig", 16, ok("fig"), after=["bench"])]
    assert go(tmp, js)[0] == 0
    codes[10] = ("c2", "k", {"m:f": "2"})
    codes[16] = ("c2", "k", {"m:f": "2"})
    rc, ran, _ = go(tmp, js)
    assert rc == 3 and ran == []                                              # nothing silently reused or repeated
    rc, ran, _ = go(tmp, js, keep_outdated=True)
    assert rc == 0 and ran == ["fig"]                                        # analysis only
    assert go(tmp, js)[:2] == (0, [])                                       # the decision is remembered
    codes[10] = ("c3", "k", {"m:f": "3"})
    rc, ran, _ = go(tmp, js, redo_outdated=[])
    assert rc == 0 and ran == ["bench", "fig"]


def test_redo_cascades_to_models_made_from_it_and_moves_files(env):
    tmp, codes = env
    mid = "resnet50__baseline__fp32__torch_eager__s42"

    def mk(name, src, prec="fp32", be="torch_eager"):
        d = tmp / "models" / "d" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "meta.json").write_text(json.dumps({"model_id": name, "source_model": src, "precision": prec, "backend": be}))
    js = [job(tmp, "base", 4, ok("base"), model=("d", mid)), job(tmp, "prune", 6, ok("prune"), ["base"], model=("d", "p")), job(tmp, "other", 5, ok("other"))]
    go(tmp, js)
    mk(mid, None), mk("trt", mid, "fp16", "tensorrt"), mk("p", mid), mk("unrelated", "zzz", "int8", "tensorrt")
    codes[4] = ("new", "k", {"m:f": "9"})
    rc, ran, _ = go(tmp, js, redo_outdated=[])
    assert rc == 0 and ran == ["base", "prune"]
    left = {p.name for p in (tmp / "models" / "d").iterdir()}
    assert left == {"unrelated"}
    assert len(list((tmp / "models" / "_superseded").rglob("meta.json"))) == 3       # moved, not deleted


def test_new_models_trigger_benchmark_but_not_training(env):
    tmp, _ = env
    a = [job(tmp, "m1", 6, ok("m1")), job(tmp, "m2", 6, "raise ValueError"), job(tmp, "bench", 10, ok("bench"), after=["m1", "m2"])]
    assert go(tmp, a)[1] == ["m1", "m2", "bench"]
    a[1] = job(tmp, "m2", 6, ok("m2"))
    assert go(tmp, a)[1] == ["m2", "bench"]


def test_missing_trained_model_stops_instead_of_retraining(env):
    tmp, _ = env
    js = [job(tmp, "t", 4, ok("t"), model=("d", "x"))]
    go(tmp, js)
    (tmp / "t.out").unlink()                                                  # e.g. the volume is not mounted
    assert go(tmp, js)[:2] == (3, [])
    assert go(tmp, js, rerun_invalid=True)[:2] == (0, ["t"])


def test_running_job_of_a_dead_runner_is_resumed(env):
    tmp, _ = env
    s = State(tmp / "run_state.json")
    s.update("a", status="running", pgid=999999, attempts=1)
    rc, ran, st = go(tmp, [job(tmp, "a", 4, ok("a"))])
    assert rc == 0 and ran == ["a"] and st.job("a")["attempts"] == 2


def test_lock_allows_one_runner(tmp_path):
    a = Lock(tmp_path / "l")
    assert a.acquire() and Lock(tmp_path / "l").held_by_other()
    code = f"import sys; sys.path.insert(0, {str(run_all.SCRIPTS)!r}); from runner.state import Lock; print(Lock({str(tmp_path / 'l')!r}).acquire())"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip() == "False"


def test_state_file_is_never_half_written(tmp_path, monkeypatch):
    s = State(tmp_path / "s.json")
    s.update("a", status="done")
    monkeypatch.setattr(os, "replace", lambda *a: (_ for _ in ()).throw(OSError("power cut")))
    with pytest.raises(OSError):
        s.update("a", status="failed")
    assert State(tmp_path / "s.json").job("a")["status"] == "done"


# ---- the real job graph ---------------------------------------------------
@pytest.mark.parametrize("seeds", [[42], [42, 43, 44]])
def test_real_job_graph(seeds):
    js = J.build(seeds, False, True)
    ids = [j.id for j in js]
    assert len(ids) == len(set(ids)) and {j.stage for j in js} == set(range(1, 17))
    pos = {i: n for n, i in enumerate(ids)}
    assert all(pos[d] < pos[j.id] for j in js for d in j.deps + j.after)                   # dependencies come first
    assert [j.stage for j in js] == sorted(j.stage for j in js)
    n = {s: sum(j.stage == s for j in js) for s in range(1, 17)}
    k = len(seeds)
    assert (n[4], n[5], n[6], n[7], n[8]) == (4 * k, 12 * k, 40 * k, 60 * k, 116 * k + 1)
    assert all((run_all.SCRIPTS / j.cmd[0]).exists() for j in js)
    assert not any("--dry_run" in j.cmd for j in js) and any("--strict" in j.cmd for j in js)


def meta_dir(tmp, mid, backend, files, **kw):
    d = config.MODELS_ROOT / "d" / mid
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"model_id": mid, "backend": backend, "files": files, **kw}))
    return d


def test_model_validation(env):
    import torch
    d = meta_dir(env[0], "a", "torch_eager", {"weights": "weights.pt"})
    assert not J.check_model("d", "a", True)[0]
    torch.save({"w": torch.ones(3)}, d / "weights.pt")
    assert J.check_model("d", "a", True) == (True, "")
    torch.save({"w": torch.tensor([1.0, float("nan")])}, d / "weights.pt")
    assert "non-finite" in J.check_model("d", "a", True)[1]
    (d / "weights.pt").write_bytes(b"garbage")
    assert "does not load" in J.check_model("d", "a", True)[1]
    meta_dir(env[0], "ao", "torchao_gpu", {})                                 # torchao variants have no weight file of their own
    assert J.check_model("d", "ao", True) == (True, "")


# ---- code tracking on the real scripts -----------------------------------
def test_benchmark_fix_does_not_touch_training(monkeypatch):
    tr = {s: codetrack.stage_symbols(s) for s in (4, 5, 6, 7)}
    b = codetrack.stage_symbols(10)
    bench_only = {k for k in b if k.startswith("efficiency_bench:")}
    assert bench_only and all(not (bench_only & set(t)) for t in tr.values())
    for t in tr.values():
        assert not any("_TrtRunner" in k or "_load_trt" in k or "qdq" in k or "config:TRT" in k or "config:EFFICIENCY" in k for k in t)
        assert "shared.resume:train_epochs" in t and "shared.data:make_loader" in t
    assert "config:CNN_KD" in tr[6] and "config:CNN_KD" not in tr[7] and "config:VIT_KD" in tr[7] and "config:VIT_KD" not in tr[6]
    assert "config:VIT_KD" not in tr[4]
    assert "shared.backends:_TrtRunner" in b


def test_config_change_is_attributed_to_the_right_stages(monkeypatch):
    before = {s: codetrack.stage_symbols(s) for s in (4, 6, 7, 10)}
    monkeypatch.setattr(config, "VIT_KD", {**config.VIT_KD, "lr": 1.0})
    assert [s for s in before if codetrack.diff(before[s], codetrack.stage_symbols(s))] == [7]
    monkeypatch.setattr(config, "EFFICIENCY", {**config.EFFICIENCY, "repeats": 9})
    assert codetrack.diff(before[10], codetrack.stage_symbols(10)) == ["config:EFFICIENCY"]


def test_comments_and_docstrings_do_not_count(tmp_path, monkeypatch):
    monkeypatch.setattr(codetrack, "SCRIPTS", tmp_path)
    monkeypatch.setitem(codetrack.STAGES, 99, (["x.py"], set(), ""))
    f = tmp_path / "x.py"
    out = []
    for src in ('def f():\n    """a"""\n    return 1\n', 'def f():\n    """b"""\n    # hi\n    return 1\n', 'def f():\n    return 2\n'):
        f.write_text(src)
        codetrack.reset_cache()
        out.append(codetrack.stage_symbols(99))
    codetrack.reset_cache()
    assert out[0] == out[1] != out[2]


# ---- estimates, storage, gpu helpers (MOCKED machine) ---------------------
def test_estimates(tmp_path):
    js = [J.Job("a", 4, [], "cnn_base:resnet50", 10), J.Job("b", 4, [], "cnn_base:resnet50", 100), J.Job("c", 6, [], "cnn_kd:resnet50", 10)]
    s = State(tmp_path / "s.json")
    assert progress.remaining(js, js, s)[1] == ["cnn_base", "cnn_kd"]            # nothing to go on: "estimating"
    s.update("a", status="done", duration_s=60)
    lo, hi = progress.estimate(js[1], js, s)
    assert lo < 600 < hi
    assert progress.remaining(js[1:], js, s)[1:] == ([], ["cnn_kd"])            # derived, flagged as rough


@pytest.mark.parametrize("fs,src,models,want", [("ext4", "/dev/nvme1n1", ["Amazon EC2 NVMe Instance Storage"], "temporary"), ("tmpfs", "tmpfs", [], "temporary"),
                                                ("ext4", "/dev/nvme0n1p1", ["Amazon Elastic Block Store"], "persistent"), ("xfs", "/dev/sda1", ["X"], "unknown")])
def test_storage_kind(fs, src, models, want):
    assert storage.classify(fs, src, models)[0] == want


def test_gpu_helpers_with_mocked_nvidia_smi(monkeypatch):
    monkeypatch.setattr(gpu.subprocess, "run", lambda cmd, **k: subprocess.CompletedProcess(cmd, 0, "NVIDIA A10G, 570.1, GPU-1, 23028, 10, 97, 61, 210.5, 1710, 6251\n", ""))
    assert "97% 61C" in gpu.line()
    monkeypatch.setattr(gpu.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError()))
    assert gpu.query() == {} and gpu.line() == "GPU n/a" and gpu.reset_clocks() == ""


def test_gpu_check_stamp_is_tied_to_the_machine(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_check, "HOME", tmp_path)
    monkeypatch.setattr(gpu_check, "fingerprint", lambda: {"gpu": "A10G", "driver": "570"})
    assert not gpu_check.stamp_valid(False)[0]
    (tmp_path / "passed.json").write_text(json.dumps({"fingerprint": {"gpu": "A10G", "driver": "570"}}))
    assert gpu_check.stamp_valid(False)[0]
    monkeypatch.setattr(gpu_check, "fingerprint", lambda: {"gpu": "A10G", "driver": "580"})
    assert "driver" in gpu_check.stamp_valid(False)[1]


def test_gpu_check_dependencies_exist():
    names = [c[0] for c in gpu_check.CHECKS]
    for i, (_, f, _r, deps) in enumerate(gpu_check.CHECKS):
        assert callable(f) and all(d in names[:i] for d in deps)
