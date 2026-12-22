#!/usr/bin/env python3
"""OPTIONAL (reads legacy checkpoints): convert them into weights-only artifacts - no retraining.

Not part of the pipeline: its output (LEGACY_EXPORT_ROOT, default <ROOT>/legacy_export_v2) is never read by
any pipeline script. Use it to report correct legacy model sizes or to inspect old models with the new tools.

Why: ViT_imgnet_train.py and the ViT KD code saved optimizer + scheduler state in the same .pth
as the weights, so file sizes were inflated (ViT-Base ~982 MB instead of ~344 MB). Sizes must be
measured from the weights in their stored dtype.

What it does, for every legacy checkpoint it recognizes:
  * loads it with torch.load(weights_only=True) (falls back to weights_only=False only with
    --trust_legacy_pickles, for your own files that contain non-tensor objects),
  * extracts the model state_dict, keeps its stored dtype (fp32 or fp16),
  * writes legacy_export_v2/<dataset>/<model_id>/{weights.pt, meta.json}
    with provenance="legacy_export", the legacy path, and legacy vs. weights-only file sizes,
  * writes optimizer/scheduler state (if any) to legacy_export_v2/<dataset>/_trainstate/.
Legacy files are only read, never modified or deleted. Legacy compression-energy numbers are NOT
carried over (they were measured incorrectly; see CHANGES.md): compression_energy_J is NaN.

    python tools/export_weights_only.py [--trust_legacy_pickles]   # everything found under the legacy roots
    python tools/export_weights_only.py --report_only              # print the size table, write nothing
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # scripts/
from shared import artifacts, config, models  # noqa: E402

CNN_LEGACY = {  # legacy filename method -> (new chain stem, precision)
    "regional_pruning": ("pruning", "fp32"), "regional_pruning_fp16": ("pruning", "fp16"),
    "hybrid_pruning": ("pruning_kd", "fp32"), "hybrid_pruning_fp16": ("pruning_kd", "fp16"),
    "slim_kd": ("kd", "fp32"), "slim_kd_fp16": ("kd", "fp16"),
    "quantization": ("baseline", "fp16"),
}
SEED = 42  # all legacy runs used seed 42


def _load(path: Path, trust: bool):
    try:
        return torch.load(path, map_location="cpu", weights_only=True), True
    except Exception as e:  # noqa: BLE001
        if not trust:
            raise RuntimeError(f"{path}: weights_only load failed ({e}); rerun with --trust_legacy_pickles "
                               f"if this is your own checkpoint") from e
        return torch.load(path, map_location="cpu", weights_only=False), False


def _split(ckpt):
    """(state_dict, train_state dict or None, extra dict)."""
    if isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
        sd = ckpt["model"]
        train = {k: ckpt[k] for k in ("optimizer", "lr_scheduler", "epoch") if k in ckpt}
        extra = {k: v for k, v in ckpt.items() if k not in ("model", "optimizer", "lr_scheduler")}
        return sd, (train or None), extra
    return ckpt, None, {}


def _precision(sd) -> str:
    fl = [v.dtype for v in sd.values() if torch.is_tensor(v) and v.is_floating_point()]
    if fl and all(d == torch.float16 for d in fl):
        return "fp16"
    if fl and all(d == torch.bfloat16 for d in fl):
        return "bf16"
    return "fp32"


def discover():
    """Yields dicts describing each legacy checkpoint."""
    for ds in config.DATASETS:
        p = config.LEGACY_CNN_BASELINES / f"{ds}_224_baseline.pth"
        if p.exists():
            yield {"path": p, "dataset": ds, "family": "cnn", "chain": "baseline", "legacy_method": "baseline"}
        d = config.LEGACY_CNN_PRUNED / ds
        for f in sorted(d.glob("*_final.pth")) if d.exists() else []:
            m = re.match(r"(.+?)_r(\d+)compressed_final\.pth$", f.name)
            if not m or m.group(1) not in CNN_LEGACY:
                print(f"  [skip] unrecognized CNN file {f.name}")
                continue
            stem, _ = CNN_LEGACY[m.group(1)]
            ratio = int(m.group(2)) / 100.0
            chain = "baseline" if stem == "baseline" else f"{stem}{ratio:g}"
            yield {"path": f, "dataset": ds, "family": "cnn", "chain": chain, "legacy_method": m.group(1),
                   "target_prune_ratio": None if stem == "baseline" else ratio}
        for arch in config.VIT_ARCHS:
            p = config.LEGACY_VIT_BASELINES / f"{arch}_{ds}_pretrained.pth"
            if p.exists():
                yield {"path": p, "dataset": ds, "family": "vit", "timm_name": arch, "chain": "baseline",
                       "legacy_method": "baseline"}
        d = config.LEGACY_VIT_PRUNED / ds
        for f in sorted(d.glob("*_final.pth")) if d.exists() else []:
            n = f.name
            if n.startswith("quantization_"):
                arch = n[len("quantization_"):].replace(f"_{ds}_final.pth", "")
                yield {"path": f, "dataset": ds, "family": "vit", "timm_name": arch, "chain": "baseline",
                       "legacy_method": "quantization"}
            elif n.startswith("kd_") and "_to_" in n:
                t, s = n[3:].replace(f"_{ds}_final.pth", "").split("_to_")
                yield {"path": f, "dataset": ds, "family": "vit", "timm_name": s, "teacher": t,
                       "chain": f"kd-{_short(s)}", "legacy_method": "kd", "student_init": "random"}
            elif n.startswith("oneshot_"):
                arch = n[len("oneshot_"):].replace(f"_{ds}_final.pth", "")
                yield {"path": f, "dataset": ds, "family": "vit_deploy", "timm_name": arch, "chain": "pruning0.5",
                       "legacy_method": "oneshot", "target_prune_ratio": 0.5}
            else:
                print(f"  [skip] unrecognized ViT file {n}")


def _short(timm_name: str) -> str:
    return timm_name.replace("_patch16_224", "")


def build_arch(item, sd, extra):
    nc = int(config.NUM_CLASSES[item["dataset"]])
    if item["family"] == "cnn":
        return models.arch_resnet(nc, models.infer_stage_planes(sd)), "resnet50"
    if item["family"] == "vit":
        src = _short(item.get("teacher", item["timm_name"]))
        return models.arch_timm_vit(item["timm_name"], nc), src
    pc = extra.get("pruning_config")
    if not pc:
        raise RuntimeError("one-shot checkpoint without pruning_config")
    arch = models.arch_deploy_vit(nc, pc["deploy_embed_dim"], pc["head_dim"], len(pc["deploy_per_layer_num_heads"]),
                                  pc["deploy_per_layer_num_heads"], pc["deploy_per_layer_mlp_dim"],
                                  final_norm_eps=1e-5)  # legacy final LayerNorm used PyTorch's default eps
    return arch, _short(item["timm_name"])


def export_one(item, trust: bool, report_only: bool):
    ckpt, safe = _load(item["path"], trust)
    sd, train, extra = _split(ckpt)
    prec = _precision(sd)
    arch, src = build_arch(item, sd, extra)
    module = models.build(arch).to(models_dtype(prec))
    module.load_state_dict(sd)            # verifies the architecture matches exactly
    chain = item["chain"] if prec == "fp32" else f"{item['chain']}+{prec}"
    mid = artifacts.make_model_id(src, chain, prec, "torch_eager", SEED)
    row = {"dataset": item["dataset"], "model_id": mid, "legacy_path": str(item["path"]),
           "legacy_file_MB": item["path"].stat().st_size / 2**20,
           "weights_MB": artifacts.weight_bytes(sd) / 2**20, "had_train_state": train is not None,
           "loaded_weights_only": safe}
    if report_only:
        return row, None
    meta = artifacts.new_meta(
        dataset=item["dataset"], arch=arch, source_arch=src, method_chain=chain, precision=prec,
        backend="torch_eager", seed=SEED, source_model=None, provenance="legacy_export",
        legacy_path=str(item["path"]), legacy_method=item["legacy_method"],
        legacy_file_bytes=item["path"].stat().st_size, target_prune_ratio=item.get("target_prune_ratio"),
        student_init=item.get("student_init"), teacher_model=item.get("teacher"),
        legacy_extra={k: v for k, v in extra.items() if isinstance(v, (int, float, str, bool, list, dict))},
        compression_energy_J=float("nan"), compression_energy_J_raw=float("nan"),
        compression_wall_s=float("nan"), compression_energy_valid=False,
        **{k: v for k, v in artifacts.measured_fields(module.float()).items() if k != "param_reduction_pct"})
    d = config.LEGACY_EXPORT_ROOT / item["dataset"] / mid
    artifacts.save_torch_artifact(module.to(models_dtype(prec)), meta, d)
    if train is not None:
        tp = config.LEGACY_EXPORT_ROOT / item["dataset"] / "_trainstate" / f"{mid}_trainstate.pth"
        tp.parent.mkdir(parents=True, exist_ok=True)
        torch.save(train, tp)
    return row, d


def models_dtype(prec):
    return {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[prec]


def fill_param_reduction(rows):
    """param_reduction_pct vs. the matched baseline (same dataset + source arch; KD vs. its teacher)."""
    for r in rows:
        if r.get("dir") is None:
            continue
        meta = artifacts.read_meta(r["dir"])
        base_id = artifacts.make_model_id(meta["source_arch"], "baseline", "fp32", "torch_eager", SEED)
        bdir = config.LEGACY_EXPORT_ROOT / meta["dataset"] / base_id
        if (bdir / artifacts.META).exists():
            b = artifacts.read_meta(bdir)
            meta["baseline_model"] = base_id
            meta["param_reduction_pct"] = 100.0 * (1 - meta["params"] / b["params"])
            meta["weight_bytes_reduction_pct"] = 100.0 * (1 - meta["weight_bytes"] / b["weight_bytes"])
            artifacts.write_meta(Path(r["dir"]), meta)
            r["param_reduction_pct"] = meta["param_reduction_pct"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trust_legacy_pickles", action="store_true")
    ap.add_argument("--report_only", action="store_true")
    args = ap.parse_args()
    rows = []
    for item in discover():
        try:
            row, d = export_one(item, args.trust_legacy_pickles, args.report_only)
            row["dir"] = d
            rows.append(row)
            print(f"  {row['model_id']:<55} {row['legacy_file_MB']:8.1f} MB -> {row['weights_MB']:8.1f} MB")
        except FileExistsError:
            print(f"  [exists] {item['path'].name}")
        except Exception as e:  # noqa: BLE001
            print(f"  [error] {item['path']}: {e}")
    if not args.report_only:
        fill_param_reduction(rows)
        out = config.RESULTS_ROOT / "legacy_export_report.csv"
        config.assert_new_output_path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"Report: {out}")


if __name__ == "__main__":
    main()
