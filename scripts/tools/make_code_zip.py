#!/usr/bin/env python3
"""Make the code-only zip to upload: dist/medcomp_code.zip. No data, models, results, caches, notebooks or secrets.

    python scripts/tools/make_code_zip.py

Only the listed folders and file types go in. The build stops if anything looks like a password, key or token.
CODE_VERSION.json inside the zip records the git commit and a hash of the files, since the zip has no .git.
"""
import hashlib
import json
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
TOP = ["setup_aws.sh", "requirements.txt", "requirements-aws.txt", "requirements-aws-tensorrt.txt", "requirements-gpu-optional.txt", "README.md",
       "CHANGES.md", "RERUN_PLAN.md", "methods_benchmark.md", "AWS_RUN.md"]
DIRS = ["scripts", "tests"]
TYPES = {".py", ".sh", ".md", ".txt", ".toml", ".cfg", ".ini"}
SECRETS = [re.compile(p) for p in (
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----", r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b", r"\b(?:hf_|ghp_|github_pat_|glpat-|xox[baprs]-)[A-Za-z0-9_\-]{16,}", r"\bsk-[A-Za-z0-9_\-]{20,}",
    r"(?i)\b(?:password|passwd|secret|api_?key|access_?key|token)\s*=\s*[\"'][^\"'\s]{8,}[\"']")]
# files whose job is to recognize secrets, with made-up examples
SCAN_EXEMPT = {"scripts/tools/make_code_zip.py", "scripts/runner/report.py", "tests/test_report.py"}


def files():
    listed = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=REPO, capture_output=True, text=True, check=True).stdout.splitlines()
    out = []
    for f in sorted(set(listed)):
        p = REPO / f
        if not p.is_file() or p.name.startswith(".") or p.is_symlink():
            continue
        if f in TOP or (f.split("/")[0] in DIRS and p.suffix in TYPES):
            out.append(f)
    return out


def main():
    fs = files()
    bad = []
    blobs = {}
    for f in fs:
        b = (REPO / f).read_bytes()
        if len(b) > 1_000_000:
            bad.append(f"{f}: {len(b) / 1e6:.1f} MB is too large for a code file")
        if f not in SCAN_EXEMPT:
            t = b.decode("utf-8", "replace")
            bad += [f"{f}:{t[:m.start()].count(chr(10)) + 1}: looks like a secret" for rx in SECRETS for m in rx.finditer(t)]
        blobs[f] = b.replace(b"\r\n", b"\n")             # Linux line endings
    if bad:
        sys.exit("NOT CREATED:\n  " + "\n  ".join(bad))
    git = lambda *a: subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout.strip()  # noqa: E731
    sha = hashlib.sha1(b"".join(k.encode() + v for k, v in sorted(blobs.items()))).hexdigest()[:12]
    blobs["CODE_VERSION.json"] = json.dumps({"git_commit": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"), "dirty": bool(git("status", "--porcelain", "--", *DIRS)),
                                             "code_sha": sha, "made": time.strftime("%Y-%m-%d %H:%M:%S"), "files": len(fs)}, indent=1).encode()
    out = REPO / "dist" / "medcomp_code.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f, b in sorted(blobs.items()):
            i = zipfile.ZipInfo(f, time.localtime()[:6])
            i.compress_type = zipfile.ZIP_DEFLATED
            i.external_attr = (0o755 if f.endswith(".sh") else 0o644) << 16
            z.writestr(i, b)
    print(f"{out}  ({out.stat().st_size / 1e3:.0f} KB, {len(blobs)} files, code {sha})")


if __name__ == "__main__":
    main()
