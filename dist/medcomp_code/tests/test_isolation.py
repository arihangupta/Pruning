"""Isolation experiment: analysis on made-up measurements with a known answer; clock control with a MOCKED nvidia-smi."""
import math
import subprocess

import numpy as np
import pandas as pd
import pytest

import isolation_experiment as iso


def rows(group="g", reps=3):
    """Baseline 100 img/s. Pruning x2, int8 x3, both x5 (not 6: interaction 5/6)."""
    out = []
    rng = np.random.default_rng(0)
    for chain, prec, speed, en in (("baseline", "int8", 3, 0.5), ("pruning0.5", "fp32", 2, 0.6), ("pruning0.5", "int8", 5, 0.25)):
        for rep in range(reps):
            drift = rng.uniform(0.8, 1.2)                      # a slow GPU day hits both of a pair equally
            c = dict(group=group, pair_sig=f"{chain}{prec}", batch_size=32, rep=rep, dataset="d", backend="tensorrt", source_arch="r", ratio=0.5,
                     achieved_unit_ratio=0.5, same_shape_as="")
            out.append({**c, "role": "baseline", "model_id": "base", "base_chain": "baseline", "method": "baseline", "precision": "fp32",
                        "throughput_img_s": 100 * drift, "energy_per_image_J": 1 / drift})
            out.append({**c, "role": "model", "model_id": chain + prec, "base_chain": chain, "method": "x", "precision": prec,
                        "throughput_img_s": 100 * drift * speed * rng.uniform(0.99, 1.01), "energy_per_image_J": en / drift})
    return pd.DataFrame(out)


def test_ratios_and_separate_effects():
    p = iso.paired_logs(rows())
    r = iso.ratios_table(p).set_index("model_id")
    assert r.loc["pruning0.5fp32", "speedup"] == pytest.approx(2, rel=0.02)
    assert r.loc["pruning0.5fp32", "speedup_ci_low"] < 2 < r.loc["pruning0.5fp32", "speedup_ci_high"] * 1.02
    assert r.loc["pruning0.5int8", "energy_ratio"] == pytest.approx(0.25, rel=0.02)          # shared drift cancels
    e = iso.effects_table(p).iloc[0]
    assert (e["speedup_size"], e["speedup_precision"], e["speedup_combined"]) == pytest.approx((2, 3, 5), rel=0.03)
    assert e["speedup_interaction"] == pytest.approx(5 / 6, rel=0.04)


def test_missing_energy_stays_missing():
    d = rows()
    d["energy_per_image_J"] = np.nan
    assert iso.ratios_table(iso.paired_logs(d))["energy_ratio"].isna().all()


def test_fit_recovers_overhead_and_rejects_bad_fits():
    bs = np.repeat([1, 8, 32, 64, 128, 256], 3)
    f = iso.fit_line(bs, (2.0 + 0.5 * bs) * np.random.default_rng(1).normal(1, 0.01, len(bs)))
    assert f["fit_ok"] and f["a_ci_low"] < 2 < f["a_ci_high"] and f["b_ci_low"] < 0.5 < f["b_ci_high"]
    bad = iso.fit_line(bs, 1 + 0.02 * bs ** 1.9)
    assert not bad["fit_ok"] and bad["fit_note"]
    assert not iso.fit_line([1, 8], [1, 2])["fit_ok"]


@pytest.mark.parametrize("m,d,e,want", [(100, 1000, 95, "model-limited"), (1000, 100, 98, "data-limited"), (100, 110, 80, "mixed"), (100, 1000, 50, "mixed"),
                                        (math.nan, 1, 1, "not measured")])
def test_limit_classification(m, d, e, want):
    assert iso.classify(m, d, e) == want


def test_saturation_flag():
    d = pd.DataFrame([dict(dataset="d", backend="b", model_id=m, batch_size=b, throughput_img_s=t)
                      for m, ts in (("flat", (90, 100, 103)), ("rising", (50, 100, 120))) for b, t in zip((64, 128, 256), ts)])
    s = iso.saturation_table(d).set_index("model_id")["not_saturated"]
    assert not s["flat"] and s["rising"]


def test_clock_table_finds_what_throughput_follows():
    r = []
    for sweep, core, mem in (("core", 1000, 5000), ("core", 2000, 5000), ("memory", 1500, 5000), ("memory", 1500, 2500)):
        r.append(dict(dataset="d", model_id="m", source_arch="a", backend="b", precision="fp32", params=1, batch_size=64, sweep=sweep, core_MHz_set=core, mem_MHz_set=mem,
                      telem_sm_clock_MHz_mean=core, telem_mem_clock_MHz_mean=mem, throughput_img_s=core * (mem ** 0.05)))
    t = iso.clock_table(pd.DataFrame(r)).iloc[0]
    assert t["core_elasticity"] == pytest.approx(1) and t["memory_elasticity"] == pytest.approx(0.05) and t["throughput_follows"] == "core clock"


def test_clock_points():
    pts = iso.clock_points({5001: [300, 900, 1200, 1800], 405: [300, 420]}, [1.0, 0.5])
    assert pts[0] == ("core", 1800, 5001) and ("memory", 300, 405) in pts and ("memory", 300, 5001) in pts


def test_clocks_are_restored_even_after_an_error(monkeypatch, tmp_path):
    calls = []

    def fake(args):
        calls.append(args[0])
        return subprocess.CompletedProcess(args, 0, "ok", "")
    monkeypatch.setattr(iso, "smi", fake)
    monkeypatch.setattr(iso, "CUDA", True)
    monkeypatch.setattr(iso.atexit, "register", lambda f: None)
    monkeypatch.setattr(iso.signal, "signal", lambda *a: None)
    monkeypatch.setattr(iso, "supported_clocks", lambda: {5001: [900, 1800]})
    monkeypatch.setattr(iso, "out_dir", lambda: tmp_path)
    monkeypatch.setattr(iso, "done", lambda k: set())
    monkeypatch.setattr(iso, "clock_models", lambda gs: [{"dataset": "d", "model_id": "m", "_dir": "x"}])
    monkeypatch.setattr(iso.backends, "load", lambda d: (_ for _ in ()).throw(RuntimeError("engine broke")))
    with pytest.raises(RuntimeError):
        iso.worker_clock([])
    assert calls[-2:] == ["-rgc", "-rmc"]


def test_clock_test_is_skipped_with_a_reason_without_permission(monkeypatch, tmp_path):
    monkeypatch.setattr(iso, "smi", lambda a: subprocess.CompletedProcess(a, 1, "", "sudo: a password is required"))
    monkeypatch.setattr(iso, "CUDA", True)
    monkeypatch.setattr(iso, "supported_clocks", lambda: {5001: [900, 1800]})
    monkeypatch.setattr(iso, "out_dir", lambda: tmp_path)
    iso.worker_clock([])
    assert "password is required" in (tmp_path / "clock_status.json").read_text()


def test_pruned_models_find_their_baseline_on_each_backend(monkeypatch):
    """Regression: 'baseline_model' names the torch_eager baseline, which must not be filtered out before the lookup."""
    def meta(chain, prec, be, planes):
        mid = f"resnet50__{chain}__{prec}__{be}__s42"
        return dict(model_id=mid, dataset="d", source_arch="resnet50", method_chain=chain, precision=prec, backend=be, seed=42, params=sum(planes), _dir=mid,
                    baseline_model=None if chain == "baseline" and be == "torch_eager" else "resnet50__baseline__fp32__torch_eager__s42",
                    arch={"family": "resnet", "num_classes": 8, "stage_planes": planes})
    big, small = [64, 128, 256, 512], [32, 64, 128, 256]
    ms = [meta(c, p, b, pl) for c, pl in (("baseline", big), ("pruning0.5", small), ("kd0.5", small)) for p, b in
          (("fp32", "torch_eager"), ("fp32", "tensorrt"), ("int8", "tensorrt"))]
    monkeypatch.setattr(iso, "CUDA", True)
    monkeypatch.setattr(iso.artifacts, "list_metas", lambda ds: ms)
    g = {x["backend"]: x for x in iso.groups(["d"])}
    assert set(g) == {"torch_eager", "tensorrt"}
    ids = [i["meta"]["model_id"] for i in g["tensorrt"]["items"]]
    assert len(ids) == 3 and any("pruning0.5__fp32" in i for i in ids)
    assert any("kd0.5" in x for i in g["tensorrt"]["items"] for x in i["same_shape_as"])
