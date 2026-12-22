"""Reduced-precision variants for every fp32 source model (review Section 3.7).

For each fp32 torch_eager source (baseline, baseline_ft, every pruned ratio, every KD student) build
the variants in config.variants_for(family):
    both families  fp16, bf16 (torch_eager) | fp32, fp16, int8 (TensorRT) | fp32, int8 (torch_cpu)
    ViT            fp32 (compiled reference), int8, int4 (torchao)
    ResNet-50      int4 (simulated: fake-quantized weights, accuracy only)
Each variant is its own artifact; its compression energy = source chain energy + this step
(calibration + conversion/engine build), measured inside shared.backends.build_variant.

A backend that is not installed is skipped and recorded (status 'skipped'); TensorRT INT8 falls back
to torch_cpu INT8 (requested_backend / fallback_reason recorded in meta.json and results rows).
TensorRT engines are GPU-architecture specific: build them on the benchmarking machine
(scripts/quantize.py can rebuild all variants without retraining anything).
"""
from __future__ import annotations

import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from . import artifacts, backends, config


def specs(family: str, only: Optional[List[str]] = None) -> List[Tuple[str, str, Optional[str]]]:
    out = config.variants_for(family)
    if only:   # e.g. ["fp16:torch_eager", "int8:tensorrt"]
        out = [s for s in out if f"{s[0]}:{s[1]}" in only or (s[2] and f"{s[2]}:{s[1]}" in only)]
    return out


def make_variants(src_dir, only: Optional[List[str]] = None, calib_n: Optional[int] = None
                  ) -> Tuple[List[Path], List[Dict[str, object]]]:
    """Build (or reuse) every variant of one source. Returns (artifact dirs, status rows)."""
    src_meta = artifacts.read_meta(src_dir)
    dirs, status = [], []
    for prec, backend, mode in specs(src_meta["arch"]["family"], only):
        row = {"source_model": src_meta["model_id"], "precision": prec, "requested_backend": backend,
               "torchao_mode": mode or ""}
        try:
            d = backends.build_variant(src_dir, prec, backend, torchao_mode=mode, reuse_existing=True,
                                       calib_n=calib_n or config.CALIB["n_images"])
            m = artifacts.read_meta(d)
            row.update(status="ok", model_id=m["model_id"], backend=m["backend"],
                       fallback_reason=m.get("fallback_reason", ""))
            if d not in dirs:
                dirs.append(d)
        except backends.BackendUnavailable as e:
            row.update(status="skipped", reason=str(e))
            print(f"  skip {prec}/{backend}: {e}")
        except Exception as e:  # noqa: BLE001 - one failed conversion must not stop the others
            row.update(status="error", reason=repr(e))
            print(f"  FAILED {prec}/{backend} for {src_meta['model_id']}:\n{traceback.format_exc()}")
        status.append(row)
    return dirs, status


def main(argv=None):
    """CLI: (re)build variants for existing fp32 sources, e.g. on the benchmarking machine."""
    import argparse
    import pandas as pd
    from . import energy
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=config.DATASETS)
    ap.add_argument("--family", default="all", choices=["all", "cnn", "vit"])
    ap.add_argument("--models", nargs="+", default=None, help="exact fp32 source model ids")
    ap.add_argument("--variants", nargs="+", default=None, help="e.g. fp16:torch_eager int8:tensorrt int4wo:torchao_gpu")
    ap.add_argument("--strict", action="store_true", help="exit 1 if any variant was skipped or fell back to another "
                    "backend (run_all.py uses this on the GPU machine)")
    ap.add_argument("--no_eval", action="store_true", help="build only; skip the test-set result rows")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args(argv)
    mb, calib_n = None, None
    if a.dry_run:
        mb, calib_n = config.DRY_RUN_BATCHES, 64
        config.enable_dry_run()
    energy.init_session(dry_run=a.dry_run)
    print(backends.describe_available())
    out = config.RESULTS_ROOT / "quantization"
    out.mkdir(parents=True, exist_ok=True)
    bad = []
    for ds in a.datasets:
        rows, status = [], []
        sources = artifacts.select(ds, a.family, a.models, fp32_sources_only=True)
        if a.models and not sources:
            raise SystemExit(f"[quantize] no such fp32 source on {ds}: {a.models}")
        for m in sources:
            print(f"[quantize] {m['model_id']}")
            dirs, st = make_variants(Path(m["_dir"]), a.variants, calib_n)
            status += st
            if not a.no_eval:
                base = artifacts.read_meta(config.artifact_dir(ds, m.get("baseline_model") or m["model_id"]))
                rows += [backends.result_row(d, base, mb) for d in dirs]
        artifacts.merge_csv(pd.DataFrame(status), out / f"{ds}_variant_status.csv", ["source_model", "precision", "requested_backend"])
        if rows:
            artifacts.merge_csv(pd.DataFrame(rows), out / f"{ds}_variants.csv", ["model_id"])
        bad += [(ds, s) for s in status if s["status"] == "error" or (a.strict and (s["status"] != "ok" or s.get("fallback_reason")))]
    if bad:
        print("FAILED variants:")
        for ds, s in bad:
            print(f"  {ds} {s['source_model']} {s['precision']}/{s['requested_backend']}: {s.get('reason') or s.get('fallback_reason')}")
        raise SystemExit(1)
