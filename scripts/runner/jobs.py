"""The jobs of the 16 stages, what they depend on, and how their outputs are validated."""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Tuple

from shared import config

STAGE_NAMES = {1: "preflight", 2: "smoke test", 3: "datasets + stats", 4: "CNN baselines", 5: "ViT baselines", 6: "CNN compression",
               7: "ViT compression", 8: "build variants", 9: "validate protocol", 10: "efficiency benchmark", 11: "isolation experiment",
               12: "bootstrap evaluation", 13: "quantization sweep", 14: "parity", 15: "impact", 16: "figures + tables"}
# training images (official MedMNIST splits); only used to scale time estimates between datasets
N_TRAIN = {"bloodmnist": 11959, "dermamnist": 7007, "pathmnist": 89996, "chestmnist": 78468}
N_TEST = {"bloodmnist": 3421, "dermamnist": 2005, "pathmnist": 7180, "chestmnist": 22433}
ARCH_COST = {"resnet50": 1.0, "vit_tiny": 0.4, "vit_small": 0.9, "vit_base": 2.6}


@dataclass
class Job:
    id: str
    stage: int
    cmd: List[str]                                    # script + arguments, relative to scripts/
    kind: str                                         # jobs of one kind have comparable durations
    size: float = 1.0                                 # relative amount of work within the kind
    deps: List[str] = field(default_factory=list)       # must be done, otherwise this job is blocked
    after: List[str] = field(default_factory=list)      # waits for them, then uses whatever succeeded
    check: Callable[[bool], Tuple[bool, str]] = None    # check(deep) -> (valid, reason)
    benchmark: bool = False                           # needs an otherwise idle GPU; clocks are reset afterwards
    model: Tuple[str, str] = None                     # (dataset, model_id) this job creates


def short(a: str) -> str:
    return a.replace("_patch16_224", "")


# ---------------------------------------------------------------------------
# Output validation: exists, loads, finite values
# ---------------------------------------------------------------------------
def rows_of(path: Path) -> List[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def finite(v) -> bool:
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def check_model(ds: str, mid: str, deep: bool) -> Tuple[bool, str]:
    d = config.MODELS_ROOT / ds / mid
    try:
        meta = json.loads((d / "meta.json").read_text())
    except FileNotFoundError:
        return False, f"{d} has no meta.json"
    except ValueError as e:
        return False, f"{d}/meta.json is damaged: {e}"
    if meta["backend"] == "torchao_gpu" and not meta.get("files"):
        return True, ""                      # rebuilt from its fp32 source at load time; meta.json is the whole artifact
    if not meta.get("files"):
        return False, f"{mid}: meta.json lists no files"
    for f in meta["files"].values():
        p = d / f
        if not p.exists() or p.stat().st_size == 0:
            return False, f"{p} is missing or empty"
    main = next(iter(meta["files"].values()))
    if meta.get("file_bytes") and (d / main).stat().st_size != meta["file_bytes"]:
        return False, f"{d / main}: {(d / main).stat().st_size} bytes, expected {meta['file_bytes']} (truncated?)"
    if deep and main == "weights.pt":
        import torch
        try:
            sd = torch.load(d / main, map_location="cpu", weights_only=True)
        except Exception as e:  # noqa: BLE001
            return False, f"{d / main} does not load: {e}"
        bad = [k for k, v in sd.items() if hasattr(v, "is_floating_point") and v.is_floating_point() and not bool(torch.isfinite(v).all())]
        if bad:
            return False, f"{mid}: non-finite weights in {bad[:3]}"
    return True, ""


def check_csv(path: Path, finite_cols: List[str] = (), where: Dict[str, str] = None, any_ok: bool = False) -> Tuple[bool, str]:
    """The table exists, has (matching) rows, and the listed columns are finite (in every row, or in at least one)."""
    if not path.exists():
        return False, f"{path} is missing"
    try:
        rs = rows_of(path)
    except Exception as e:  # noqa: BLE001
        return False, f"{path} does not load: {e}"
    rs = [r for r in rs if all(r.get(k) == v for k, v in (where or {}).items())]
    if not rs:
        return False, f"{path} has no rows" + (f" for {where}" if where else "")
    for c in finite_cols:
        ok = [finite(r.get(c)) for r in rs]
        if not (any(ok) if any_ok else all(ok)):
            return False, f"{path}: column {c} has non-finite values"
    return True, ""


def _all(*checks) -> Tuple[bool, str]:
    for ok, why in checks:
        if not ok:
            return ok, why
    return True, ""


def model_check(ds, mid, csv_path):
    return lambda deep: _all(check_model(ds, mid, deep), check_csv(csv_path(), ["test_auc_macro"], {"model_id": mid}))


def variants_check(ds, mid, family, strict):
    def f(deep):
        p = config.RESULTS_ROOT / "quantization" / f"{ds}_variant_status.csv"
        if not p.exists():
            return False, f"{p} is missing"
        rs = {(r["precision"], r["requested_backend"]): r for r in rows_of(p) if r["source_model"] == mid}
        for prec, be, _ in config.variants_for(family):
            r = rs.get((prec, be))
            if r is None:
                return False, f"{mid}: {prec}/{be} was not attempted"
            if r["status"] == "error" or (strict and (r["status"] != "ok" or r.get("fallback_reason"))):
                return False, f"{mid}: {prec}/{be} {r['status']}: {r.get('reason') or r.get('fallback_reason')}"
            if r["status"] == "ok":
                ok, why = _all(check_model(ds, r["model_id"], deep), check_csv(
                    config.RESULTS_ROOT / "quantization" / f"{ds}_variants.csv", ["test_auc_macro"], {"model_id": r["model_id"]}))
                if not ok:
                    return ok, why
        return True, ""
    return f


# ---------------------------------------------------------------------------
# Job list
# ---------------------------------------------------------------------------
def build(seeds: List[int], dry_run: bool, has_gpu: bool) -> List[Job]:
    R = lambda *p: config.RESULTS_ROOT.joinpath(*p)  # noqa: E731 - evaluated late: --dry_run changes the root
    J: List[Job] = []
    energy_cols = ["energy_per_image_J"] if has_gpu else []      # without a GPU there is no energy counter
    strict = has_gpu and not dry_run
    dsets = config.DATASETS

    def add(*a, **k):
        J.append(Job(*a, **k))
        return a[0]

    add("preflight", 1, ["runner/preflight.py"], "preflight", check=lambda deep: (True, ""))
    smoke = add("smoke", 2, ["runner/gpu_check.py"], "smoke", deps=["preflight"], check=lambda deep: _smoke_ok(dry_run))
    pre = add("data:pretrained", 3, ["tools/fetch_pretrained.py"], "pretrained", deps=[smoke], check=lambda deep: (True, ""))
    for ds in dsets:
        add(f"data:{ds}", 3, ["data_pipeline/build_datasets.py", "--datasets", ds], "data", N_TRAIN[ds], deps=[smoke],
            check=lambda deep, ds=ds: _data_ok(ds, dry_run))
        add(f"cache:{ds}", 3, ["data_pipeline/build_caches.py", "--datasets", ds], "cache", N_TEST[ds], deps=[f"data:{ds}"],
            check=lambda deep, ds=ds: _cache_ok(ds, dry_run))
    add("data:stats", 3, ["data_pipeline/dataset_stats.py"], "stats", deps=[f"data:{d}" for d in dsets],
        check=lambda deep: check_csv(R("data", "table1_dataset_stats.csv")))

    fp32: Dict[str, List[Tuple[str, str, str]]] = {d: [] for d in dsets}      # ds -> (model id, family, job id)
    mid = lambda src, chain, s: f"{src}__{chain}__fp32__torch_eager__s{s}"  # noqa: E731

    def train_job(jid, stage, cmd, kind, ds, model, fam, deps, table):
        add(jid, stage, cmd, kind, N_TRAIN[ds], deps=deps, model=(ds, model), check=model_check(ds, model, table))
        fp32[ds].append((model, fam, jid))
        return jid

    for s in seeds:
        for ds in dsets:
            base = [f"cache:{ds}", pre]
            train_job(f"cnn_base:{ds}:s{s}", 4, ["cnn_pipeline/CNN_train.py", "--datasets", ds, "--seeds", str(s)], "cnn_base:resnet50",
                      ds, mid("resnet50", "baseline", s), "resnet", base, lambda ds=ds: R("baselines", f"{ds}_baselines.csv"))
    for s in seeds:
        for ds in dsets:
            for a in config.VIT_ARCHS:
                train_job(f"vit_base:{ds}:{short(a)}:s{s}", 5, ["ViT_pipeline/ViT_imgnet_train.py", "--datasets", ds, "--archs", a, "--seeds", str(s)],
                          f"vit_base:{short(a)}", ds, mid(short(a), "baseline", s), "timm_vit", [f"cache:{ds}", pre],
                          lambda ds=ds: R("baselines", f"{ds}_baselines.csv"))
    for s in seeds:
        for ds in dsets:
            tab = lambda ds=ds, s=s: R("cnn_compression", f"{ds}_compression_s{s}.csv")  # noqa: E731
            cmd = ["cnn_pipeline/CNN_pruning.py", "--fp32_only", "--datasets", ds, "--seeds", str(s)]
            dep = [f"cnn_base:{ds}:s{s}"]
            train_job(f"cnn_ft:{ds}:s{s}", 6, cmd + ["--methods", "baseline_ft"], "cnn_ft:resnet50", ds, mid("resnet50", "baseline_ft", s),
                      "resnet", dep, tab)
            for r in config.PRUNE_RATIOS:
                for m in ("pruning", "pruning_kd", "kd"):
                    train_job(f"cnn_{m}:{ds}:r{r:g}:s{s}", 6, cmd + ["--methods", m, "--ratios", f"{r:g}"], f"cnn_{m}:resnet50", ds,
                              mid("resnet50", f"{m}{r:g}", s), "resnet", dep, tab)
    for s in seeds:
        for ds in dsets:
            tab = lambda ds=ds, s=s: R("vit_compression", f"{ds}_compression_s{s}.csv")  # noqa: E731
            cmd = ["ViT_pipeline/ViT_pruning.py", "--fp32_only", "--datasets", ds, "--seeds", str(s)]
            for a in config.VIT_ARCHS:
                dep = [f"vit_base:{ds}:{short(a)}:s{s}"]
                train_job(f"vit_ft:{ds}:{short(a)}:s{s}", 7, cmd + ["--archs", a, "--no_kd", "--no_pruning"], f"vit_ft:{short(a)}", ds,
                          mid(short(a), "baseline_ft", s), "timm_vit", dep, tab)
                for r in config.PRUNE_RATIOS:
                    train_job(f"vit_pruning:{ds}:{short(a)}:r{r:g}:s{s}", 7, cmd + ["--archs", a, "--no_kd", "--no_extra_ft", "--ratios", f"{r:g}"],
                              f"vit_pruning:{short(a)}", ds, mid(short(a), f"pruning{r:g}", s), "deploy_vit", dep, tab)
            for t, st in config.VIT_KD_PAIRS:
                train_job(f"vit_kd:{ds}:{short(t)}-{short(st)}:s{s}", 7,
                          cmd + ["--archs", t, "--no_extra_ft", "--no_pruning", "--kd_pairs", f"{t}:{st}"], f"vit_kd:{short(t)}", ds,
                          mid(short(t), f"kd-{short(st)}", s), "timm_vit", [f"vit_base:{ds}:{short(x)}:s{s}" for x in (t, st)], tab)
    variants = []
    for ds in dsets:
        for m, fam, jid in fp32[ds]:
            variants.append(add(f"variants:{ds}:{m}", 8, ["quantize.py", "--datasets", ds, "--models", m] + (["--strict"] if strict else []),
                                f"variants:{m.split('__')[0]}", N_TEST[ds] + 5000, deps=[jid], check=variants_check(ds, m, fam, strict)))
    sig = add("signatures", 8, ["efficiency_bench.py", "--signatures_only"], "signatures", after=variants,
              check=lambda deep: check_csv(R("efficiency", "signatures.csv")))
    lock = ["--lock_clocks"] if has_gpu else []
    val = add("validate", 9, ["validate_protocol.py"] + lock, "validate", deps=[sig], benchmark=True,
              check=lambda deep: _json_ok(R("efficiency", "protocol_validation.json"), "energy_min_s"))
    eff = add("efficiency", 10, ["efficiency_bench.py"] + lock, "efficiency", deps=[val], benchmark=True, check=lambda deep: _all(
        check_csv(R("efficiency", "timing.csv"), ["throughput_img_s"]), check_csv(R("efficiency", "energy.csv"), energy_cols, any_ok=True),
        _covered(R("efficiency", "signatures.csv"), R("efficiency", "timing.csv"))))
    iso = add("isolation", 11, ["isolation_experiment.py"], "isolation", deps=[sig], after=[eff], benchmark=True, check=lambda deep: _all(
        check_csv(R("isolation", "ratios.csv"), ["speedup"] + (["energy_ratio"] if has_gpu else []), any_ok=False),
        check_csv(R("isolation", "end_to_end.csv"), ["end_to_end_img_s"])))
    boots = []
    for ds in dsets:
        boots.append(add(f"bootstrap:{ds}", 12, ["bootstrap_eval.py", "--datasets", ds], "bootstrap", N_TEST[ds],
                         after=[v for v in variants if v.startswith(f"variants:{ds}:")],
                         check=lambda deep, ds=ds: check_csv(R("bootstrap", f"{ds}_ci.csv"))))
    sweep = add("sweep", 13, ["quantization_sweep.py", "--no_build"], "sweep", after=boots + variants,
                check=lambda deep: check_csv(R("quantization", "sweep.csv")))
    par = add("parity", 14, ["parity_analysis.py"], "parity", deps=[eff],
              check=lambda deep: check_csv(R("parity", "parity.csv")) if has_gpu else _exists(R("parity", "parity.csv")))
    imp = add("impact", 15, ["impact_analysis.py"], "impact", deps=[par],
              check=lambda deep: check_csv(R("impact", "impact.csv")) if has_gpu else _exists(R("impact", "impact.csv")))
    for n, script in (("figures", "make_figures.py"), ("tables", "make_paper_tables.py")):
        add(n, 16, [script], n, after=boots + [sweep, par, imp, eff, iso], check=lambda deep, n=n: _nonempty_dir(R(n)))
    if dry_run:
        for j in J:
            if j.id != "data:pretrained":
                j.cmd = j.cmd + ["--dry_run"]
    return J


def _exists(p):
    return (True, "") if p.exists() else (False, f"{p} is missing")


def _json_ok(p, key):
    try:
        v = json.loads(p.read_text())
    except Exception as e:  # noqa: BLE001
        return False, f"{p}: {e}"
    return (True, "") if finite(v.get(key)) else (False, f"{p}: {key} is not a number")


def _nonempty_dir(d):
    return (True, "") if d.exists() and any(p.is_file() and p.stat().st_size for p in d.rglob("*")) else (False, f"{d} has no files")


def _covered(sig_csv, timing_csv):
    """Every signature that can run here has at least one timing measurement."""
    want = {r["signature"] for r in rows_of(sig_csv)}
    have = {r["signature"] for r in rows_of(timing_csv)}
    miss = want - have
    return (True, "") if not miss else (False, f"{len(miss)} of {len(want)} signatures have no timing: {sorted(miss)[:3]}")


def _data_ok(ds, dry_run):
    d = config.DATA_ROOT / f"{ds}_{config.IMG_SIZE}"
    if not d.exists() and config.SYNTHETIC_DATA:
        return True, ""
    import numpy as np
    try:
        man = json.loads((config.DATA_ROOT / "manifest.json").read_text())[ds]["splits"]
        for sp in config.SPLITS:
            for k in ("images", "labels"):
                a = np.load(d / f"{sp}_{k}.npy", mmap_mode="r")
                if list(a.shape) != man[sp][k]["shape"]:
                    return False, f"{ds} {sp}_{k}: shape {a.shape} != manifest {man[sp][k]['shape']}"
    except Exception as e:  # noqa: BLE001
        return False, f"{ds}: {type(e).__name__}: {e}"
    return True, ""


def _cache_ok(ds, dry_run):
    if not (config.DATA_ROOT / f"{ds}_{config.IMG_SIZE}").exists() and config.SYNTHETIC_DATA:
        return True, ""
    for sp in ("val", "test"):
        for f in (f"{ds}_{sp}_u8.npy", f"{ds}_{sp}_labels.npy", f"{ds}_{sp}.json"):
            if not (config.CACHE_ROOT / "tensors" / f).exists():
                return False, f"cache {f} is missing"
    return True, ""


def _smoke_ok(dry_run):
    from . import gpu_check
    return gpu_check.stamp_valid(dry_run)
