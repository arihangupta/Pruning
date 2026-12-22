#!/usr/bin/env bash
# Set up the AWS GPU instance. Safe to run again at any time: it only adds what is missing.
#
#     export MEDCOMP_ROOT=$HOME/medcomp      # data, models, results, environment: persistent, OUTSIDE the code
#     bash setup_aws.sh
#
# It never installs, updates or removes the NVIDIA driver.
set -euo pipefail

CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="${MEDCOMP_ROOT:-$HOME/medcomp}"
say()  { printf '\n== %s\n' "$*"; }
die()  { printf '\nSETUP STOPPED: %s\n' "$*" >&2; exit 1; }

say "Folders"
mkdir -p "$ROOT"
ROOT="$(cd "$ROOT" && pwd -P)"
case "$ROOT/" in "$CODE"/*) die "MEDCOMP_ROOT ($ROOT) is inside the code folder ($CODE). A code upload could overwrite results. Choose another folder." ;; esac
echo "code folder:       $CODE"
echo "persistent folder: $ROOT"

say "Machine"
[ "$(uname -s)" = Linux ] || die "this script is for the Linux GPU instance, not $(uname -s)"
[ "$(uname -m)" = x86_64 ] || die "the pinned TensorRT packages exist only for x86_64; this is $(uname -m) (use g5/g6/p4/p5, not g5g)"
GLIBC="$(getconf GNU_LIBC_VERSION | awk '{print $2}')"
[ "$(printf '%s\n2.28\n' "$GLIBC" | sort -V | head -1)" = 2.28 ] || die "glibc $GLIBC is too old (need 2.28+: Ubuntu 20.04+, Amazon Linux 2023)"
command -v nvidia-smi >/dev/null || die "no NVIDIA driver (nvidia-smi is missing). Use an AWS Deep Learning AMI. I do not install drivers."
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv || die "nvidia-smi does not work. I do not touch the driver; paste this output to me."
DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
[ "${DRIVER%%.*}" -ge 525 ] || die "driver $DRIVER is older than 525, which CUDA 12 needs. Ask before changing it; I did not."
[ "${DRIVER%%.*}" -ge 570 ] || echo "note: driver $DRIVER is older than CUDA 12.8's own (570); this normally works through minor-version compatibility, --gpu_check will tell"

say "Python environment"
VENV="$ROOT/venv"
if [ ! -x "$VENV/bin/python" ] || ! "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
    PY=""
    for v in 3.11 3.10 3.12; do command -v "python$v" >/dev/null && { PY="python$v"; break; }; done
    [ -n "$PY" ] || die "need Python 3.10, 3.11 or 3.12. On Ubuntu: sudo apt-get install -y python3-venv ; on Amazon Linux 2023: sudo dnf install -y python3.11"
    if ! "$PY" -c 'import ensurepip' 2>/dev/null; then
        echo "installing the venv module for $PY"
        sudo apt-get update -qq && sudo apt-get install -y "$PY-venv" || die "could not install $PY-venv"
    fi
    "$PY" -m venv "$VENV"
fi
"$VENV/bin/python" --version
export PIP_DISABLE_PIP_VERSION_CHECK=1
NEED_GB=20; FREE_GB="$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)"
STAMP="$VENV/.medcomp_requirements"
WANT="$(cat "$CODE/requirements-aws.txt" "$CODE/requirements-aws-tensorrt.txt" | sha256sum | cut -d' ' -f1)"
if [ "$(cat "$STAMP" 2>/dev/null || true)" = "$WANT" ]; then
    echo "packages already installed"
else
    [ "$FREE_GB" -ge "$NEED_GB" ] || die "only $FREE_GB GB free in $ROOT; the packages need about $NEED_GB GB"
    "$VENV/bin/python" -m pip install --quiet --upgrade pip wheel "setuptools<81"
    "$VENV/bin/python" -m pip install -r "$CODE/requirements-aws.txt"
    "$VENV/bin/python" -m pip install -r "$CODE/requirements-aws-tensorrt.txt"
    "$VENV/bin/python" -m pip check || echo "note: pip check reported the conflicts above; --gpu_check decides whether they matter"
    echo "$WANT" > "$STAMP"
fi

# one line to use in every new terminal: source $MEDCOMP_ROOT/activate.sh
cat > "$ROOT/activate.sh.tmp" <<ACT
export MEDCOMP_ROOT="$ROOT"
export MEDCOMP_CODE="$CODE"
source "$VENV/bin/activate"
ACT
mv "$ROOT/activate.sh.tmp" "$ROOT/activate.sh"

say "Versions and GPU test"
"$VENV/bin/python" - <<'PY'
import platform, sys
import torch, torchvision, torchao, timm, onnx, tensorrt
print("python", platform.python_version(), "| torch", torch.__version__, "| torchvision", torchvision.__version__, "| CUDA (torch)", torch.version.cuda,
      "| torchao", torchao.__version__, "| timm", timm.__version__, "| onnx", onnx.__version__, "| TensorRT", tensorrt.__version__)
if not torch.cuda.is_available():
    sys.exit("PyTorch cannot use the GPU")
print("PyTorch sees:", torch.cuda.get_device_name(0), "| simple GPU sum:", float(torch.ones(1000, device="cuda").sum()))
PY

say "Storage"
df -h "$ROOT"
FREE_GB="$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)"
[ "$FREE_GB" -ge 120 ] || echo "WARNING: $FREE_GB GB free; 120 GB or more is recommended for data, models and engines (60 GB is the hard minimum)"
RC=0; "$VENV/bin/python" "$CODE/scripts/runner/storage.py" "$ROOT" || RC=$?
if [ "$RC" -eq 3 ]; then
    printf '\n!!!!!!!! WARNING: %s is on TEMPORARY storage. Everything in it is LOST when the instance stops.\n' "$ROOT"
    printf '!!!!!!!! Put MEDCOMP_ROOT on an EBS volume (usually anything under $HOME) and run this script again.\n'
elif [ "$RC" -ne 0 ]; then
    echo "WARNING: could not confirm that this folder survives an instance stop; check it is on an EBS volume"
fi

say "Optional permissions"
if sudo -n true 2>/dev/null; then echo "passwordless sudo: yes (benchmarks can lock clocks, the clock test can run)"; else echo "passwordless sudo: no (benchmarks run with unlocked clocks, the clock test is skipped)"; fi
command -v tmux >/dev/null && echo "tmux: yes" || echo "tmux is missing: sudo apt-get install -y tmux   (or: sudo dnf install -y tmux)"

say "Setup finished. Next:"
echo "source $ROOT/activate.sh"
echo "python $CODE/scripts/run_all.py --gpu_check"
