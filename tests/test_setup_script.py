"""setup_aws.sh with STUBBED system commands (nvidia-smi, df, pip, ...). Checks its decisions, not a real installation."""
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
STUBS = {
    "uname": '[ "$1" = -m ] && echo x86_64 || echo Linux', "getconf": "echo glibc 2.35", "sha256sum": "cksum",
    "nvidia-smi": 'case "$*" in *driver_version\\ --format=csv,noheader*) echo "${DRV:-570.86}";; *) echo "A10G, ${DRV:-570.86}, 24564 MiB";; esac',
    "df": 'case "$1" in -BG) printf "Avail\\n ${FREE:-300}G\\n";; *) echo disk;; esac', "sudo": 'echo "sudo $*" >> "$CALLS"; exit 1',
    "python3.11": '''if [ "$1" = -m ] && [ "$2" = venv ]; then mkdir -p "$3/bin"; cp "$0" "$3/bin/python"; exit 0; fi
if [ "$1" = -m ] && [ "$2" = pip ]; then echo "pip $*" >> "$CALLS"; fi
case "$*" in *storage.py*) exit ${STORAGE:-0};; esac
[ "$1" = - ] && cat > /dev/null; exit 0''',
}


@pytest.fixture
def box(tmp_path):
    code, b = tmp_path / "code", tmp_path / "bin"
    (code / "scripts" / "runner").mkdir(parents=True)
    b.mkdir()
    for f in ("setup_aws.sh", "requirements-aws.txt", "requirements-aws-tensorrt.txt"):
        shutil.copy(REPO / f, code / f)
    for n, body in STUBS.items():
        (b / n).write_text("#!/bin/bash\n" + body + "\n")
        (b / n).chmod(0o755)

    def run(root=tmp_path / "data", **env):
        calls = tmp_path / "calls"
        calls.write_text("")
        e = {"PATH": f"{b}:/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(tmp_path), "MEDCOMP_ROOT": str(root), "CALLS": str(calls), **env}
        r = subprocess.run(["bash", str(code / "setup_aws.sh")], env=e, capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr, calls.read_text()
    return run, tmp_path


def test_installs_once_and_is_safe_to_rerun(box):
    run, tmp = box
    rc, out, calls = run()
    assert rc == 0 and "Setup finished" in out and "requirements-aws-tensorrt.txt" in calls
    assert f'MEDCOMP_ROOT="{(tmp / "data").resolve()}"' in (tmp / "data" / "activate.sh").read_text()
    rc, out, calls = run()
    assert rc == 0 and "already installed" in out and "install" not in calls


def test_refuses_and_warns(box):
    run, tmp = box
    rc, out, _ = run(root=tmp / "code" / "results")
    assert rc == 1 and "inside the code folder" in out
    rc, out, calls = run(DRV="470.1")
    assert rc == 1 and "470.1" in out and "install" not in calls
    rc, out, _ = run(FREE="5")
    assert rc == 1 and "GB free" in out
    rc, out, _ = run(STORAGE="3")
    assert rc == 0 and "TEMPORARY storage" in out


def test_never_touches_the_driver_and_uses_lf():
    b = (REPO / "setup_aws.sh").read_bytes()
    assert b"\r" not in b
    import re
    t = b.decode()
    system = re.findall(r"(?:apt-get|apt|dnf|yum)\s+install[^|;&)]*", t)
    assert system and not any(re.search(r"nvidia|cuda|driver", x, re.I) for x in system)
    assert not re.search(r"ubuntu-drivers|modprobe|rmmod|\.run\b|\breboot\b", t)
