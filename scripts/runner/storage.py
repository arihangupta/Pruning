#!/usr/bin/env python3
"""Is a folder on storage that disappears when the EC2 instance stops?  (standard library only)

    python3 storage.py /path        prints one line; exit 0 = persistent, 3 = temporary, 4 = unknown
"""
import os
import re
import subprocess
import sys


def _run(cmd):
    try:
        return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=20).stdout.decode().strip()
    except Exception:  # noqa: BLE001
        return ""


def _existing(path):
    path = os.path.abspath(path)
    while not os.path.exists(path):
        path = os.path.dirname(path)
    return path


def classify(fstype, source, models):
    """Pure decision. models = disk model strings behind the mount."""
    text = " | ".join(models)
    if fstype in ("tmpfs", "ramfs", "devtmpfs"):
        return "temporary", "%s lives in RAM and is lost on every stop or reboot" % fstype
    if "Instance Storage" in text:
        return "temporary", "%s is EC2 instance storage: everything on it is LOST when the instance stops" % source
    if "Elastic Block Store" in text or fstype.startswith("nfs") or fstype in ("efs", "lustre"):
        return "persistent", "%s (%s)" % (source, text or fstype)
    return "unknown", "could not tell whether %s (%s %s) survives an instance stop" % (source, fstype, text)


def check(path):
    p = _existing(path)
    out = _run(["findmnt", "-n", "-o", "FSTYPE,SOURCE", "-T", p]).split(None, 1)
    if len(out) != 2:
        return "unknown", "findmnt is not available here"
    fstype, source = out[0], re.sub(r"\[.*\]$", "", out[1].strip())
    models = [x.strip() for x in _run(["lsblk", "-s", "-n", "-o", "MODEL", source]).splitlines() if x.strip()]
    return classify(fstype, source, sorted(set(models)))


if __name__ == "__main__":
    kind, why = check(sys.argv[1])
    print("%s: %s" % (kind.upper(), why))
    sys.exit({"persistent": 0, "temporary": 3}.get(kind, 4))
