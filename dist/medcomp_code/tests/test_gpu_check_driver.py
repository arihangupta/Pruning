"""--gpu_check driver with a MOCKED 'GPU present' answer: goes on after failures and never passes by accident. Says nothing about GPU features."""
import sys

from runner import gpu, gpu_check


def test_continues_past_failures_and_does_not_pass(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gpu_check, "HOME", tmp_path)
    monkeypatch.setattr(gpu, "query", lambda: {"name": "FAKE", "driver_version": "0"})
    monkeypatch.setattr(gpu, "reset_clocks", lambda: "")
    keep = ("environment", "nvml_energy", "clock_permissions", "rapl_cpu_energy")          # really run, on a machine without a GPU
    monkeypatch.setattr(gpu_check, "CHECKS", [c for c in gpu_check.CHECKS if c[0] in keep])
    monkeypatch.setattr(sys, "argv", ["gpu_check.py"])
    assert gpu_check.main() == 1
    t = (tmp_path / "report.txt").read_text()
    assert "[FAIL] environment" in t and "[SKIP] nvml_energy  needs environment" in t and "[WARN] clock_permissions" in t and "rapl_cpu_energy" in t
    assert not (tmp_path / "passed.json").exists() and not gpu_check.stamp_valid(False)[0]
