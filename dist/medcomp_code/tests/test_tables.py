"""Result readers and the isolation tables on made-up files."""
import numpy as np
import pandas as pd

import make_paper_tables as T
from shared import config, results


def test_empty_result_files_are_readable(tmp_path):
    pd.DataFrame().to_csv(tmp_path / "e.csv", index=False)
    assert results.read_csv(tmp_path / "e.csv").empty and results.read_csv(tmp_path / "none.csv").empty


def test_isolation_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_ROOT", tmp_path)
    d = tmp_path / "isolation"
    d.mkdir()
    k = dict(dataset="d", backend="tensorrt", source_arch="r", method="pruning", ratio=0.5, achieved_unit_ratio=0.49, precision="int8", baseline="b")
    ci = lambda c, v: {c: v, f"{c}_ci_low": v - 0.1, f"{c}_ci_high": v + 0.1}  # noqa: E731
    pd.DataFrame([{**k, "model_id": m, "batch_size": b, **ci("speedup", v), **ci("energy_ratio", 1 / v)}
                  for m, vs in (("m1", (1.5, 4.0)), ("m2", (1.2, 2.0))) for b, v in zip((1, 256), vs)]).to_csv(d / "ratios.csv", index=False)
    pd.DataFrame([dict(dataset="d", backend="tensorrt", model_id=m, a_ms=1.0, b_ms_per_image=0.1, fit_ok=f) for m, f in (("m1", True), ("m2", False))]).to_csv(d / "fits.csv", index=False)
    pd.DataFrame([dict(dataset="d", backend="tensorrt", model_id="m1", pipeline=p, batch_size=64, end_to_end_speedup=1.1, limited_by=w)
                  for p, w in (("pil", "data-limited"), ("cached", "model-limited"))]).to_csv(d / "end_to_end.csv", index=False)
    pd.DataFrame().to_csv(d / "effects.csv", index=False)
    t = T.isolation_tables()
    s = t["isolation_summary"].set_index("model_id")
    assert len(s) == 2 and s.loc["m1", "speedup_bs1"] == "1.50 [1.40, 1.60]" and s.loc["m1", "speedup_largest_bs"].startswith("4.00")
    assert s.loc["m1", "fixed_overhead_ms"] == 1.0 and np.isnan(s.loc["m2", "fixed_overhead_ms"])      # poor fit: not used
    assert s.loc["m1", "limited_by_pil"] == "data-limited" and t["isolation_effects"].empty


def test_no_isolation_results_yet(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_ROOT", tmp_path)
    assert T.isolation_tables() == {}
