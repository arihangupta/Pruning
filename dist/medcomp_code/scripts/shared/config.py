"""Single source of truth for paths, seeds, datasets, and hyperparameters.

Project root: MEDCOMP_ROOT, default = this git checkout (so a fresh clone on the AWS instance works with
no configuration; data_v2/, models_v2/, results_v2/, cache_v2/ are created next to scripts/ and are
git-ignored). Point MEDCOMP_ROOT at a larger volume (e.g. an EBS mount) if the root disk is small.
The pipeline reads only
its own inputs (DATA_ROOT, built by data_pipeline/build_datasets.py) and its own outputs
(MODELS_ROOT, RESULTS_ROOT, CACHE_ROOT). Nothing reads legacy data, checkpoints or results,
except the two OPTIONAL tools in scripts/tools/ (export_weights_only.py, legacy_repro_check.py),
which use the LEGACY_* paths at the bottom of this file.

Decisions that had more than one reasonable answer are implemented with the default from the
review and exposed here as flags (marked "FLAG").
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Roots
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("MEDCOMP_ROOT", REPO_ROOT))

DATA_ROOT = Path(os.environ.get("MEDCOMP_DATA", ROOT / "data_v2"))         # build_datasets.py output
RESULTS_ROOT = Path(os.environ.get("MEDCOMP_RESULTS", ROOT / "results_v2"))
MODELS_ROOT = Path(os.environ.get("MEDCOMP_MODELS", ROOT / "models_v2"))
CACHE_ROOT = Path(os.environ.get("MEDCOMP_CACHE", ROOT / "cache_v2"))      # uint8 test tensors, calib sets
LOGS_ROOT = RESULTS_ROOT / "logs"

# Artifact layout: MODELS_ROOT/<dataset>/<model_id>/{meta.json, weights.pt | model.engine | model.ts}
# Training state (optimizer/scheduler) lives in MODELS_ROOT/<dataset>/_trainstate/<model_id>_trainstate.pth


def artifact_dir(dataset: str, model_id: str) -> Path:
    return MODELS_ROOT / dataset / model_id


def trainstate_path(dataset: str, model_id: str) -> Path:
    return MODELS_ROOT / dataset / "_trainstate" / f"{model_id}_trainstate.pth"


# ---------------------------------------------------------------------------
# Datasets (all four are the full official MedMNIST+ 224x224 splits; no trimming or balancing)
# ---------------------------------------------------------------------------
DATASETS = ["bloodmnist", "dermamnist", "pathmnist", "chestmnist"]
MULTI_LABEL_DATASETS = {"chestmnist"}
NUM_CLASSES = {"bloodmnist": 8, "dermamnist": 7, "pathmnist": 9, "chestmnist": 14}
IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SPLITS = ["train", "val", "test"]

# Every dataset is a folder DATA_ROOT/<name>_224/{split}_images.npy, {split}_labels.npy (uncompressed,
# memory-mapped with mmap_mode="r"), written split by split by build_datasets.py from the official
# MedMNIST <name>_224.npz (URL + MD5 from medmnist.INFO, recorded in DATA_ROOT/manifest.json).
DATASET_SOURCES = {name: ("npy_dir", DATA_ROOT / f"{name}_{IMG_SIZE}") for name in DATASETS}

# ---------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------
TRAIN_SEEDS = [int(x) for x in os.environ.get("MEDCOMP_SEEDS", "42").split()]   # e.g. MEDCOMP_SEEDS="42 43 44"
EVAL_SEED = 42              # bootstrap / calibration-subset sampling

# ---------------------------------------------------------------------------
# Architectures
# ---------------------------------------------------------------------------
CNN_ARCH = "resnet50"
VIT_ARCHS = ["vit_tiny_patch16_224", "vit_small_patch16_224", "vit_base_patch16_224"]
# FLAG: which ImageNet checkpoint "pretrained" means. The default checkpoint behind a bare timm name changed
# in timm 0.9 (e.g. vit_base_patch16_224: augreg -> augreg2). Pinning the tag makes every timm version
# start from the same weights; "augreg_in21k_ft_in1k" is what timm < 0.9 loaded for tiny/small/base.
# None = whatever the installed timm's default is (recorded in meta as pretrained_tag).
VIT_PRETRAINED_TAG = "augreg_in21k_ft_in1k"
VIT_KD_PAIRS = [  # (teacher, student)
    ("vit_base_patch16_224", "vit_small_patch16_224"),
    ("vit_base_patch16_224", "vit_tiny_patch16_224"),
    ("vit_small_patch16_224", "vit_tiny_patch16_224"),
]

# ---------------------------------------------------------------------------
# Baseline training (shared protocol for CNN and ViT; Section 3.1)
# ---------------------------------------------------------------------------
TRAIN = {
    # Baseline fine-tuning recipes (shared/train.py). 'cnn' and 'vit' are the parity recipe of
    # Section 3.1: AdamW + linear warmup + cosine, early stopping and best-validation checkpoint
    # selected on SELECTION_METRIC. Epochs/patience are counted on the validation metric.
    "cnn": dict(optimizer="adamw", lr=1e-4, min_lr=1e-6, weight_decay=0.005, scheduler="warmup_cosine",
                warmup_epochs=3, epochs=50, early_stop_patience=10, select="best", grad_clip=1.0,
                batch_size=32, augment="none", num_workers=4),
    "vit": dict(optimizer="adamw", lr=1e-4, min_lr=1e-6, weight_decay=0.005, scheduler="warmup_cosine",
                warmup_epochs=3, epochs=50, early_stop_patience=10, select="best", grad_clip=1.0,
                batch_size=64, augment="vit_standard", num_workers=4),
    # LEGACY REPRODUCTION ONLY (tools/legacy_repro_check.py): the old CNN_train.py recipe. Adam 1e-3,
    # constant LR, 10 epochs, final epoch saved (ChestMNIST: 30 epochs, early stop patience 5).
    "cnn_legacy": dict(optimizer="adam", lr=1e-3, min_lr=1e-3, weight_decay=0.0, scheduler="constant",
                       warmup_epochs=0, epochs=10, early_stop_patience=0, select="last", grad_clip=None,
                       batch_size=32, augment="none", num_workers=2,
                       multilabel_overrides=dict(epochs=30, early_stop_patience=5)),
}
CNN_TRAIN_RECIPE = "cnn"   # FLAG: 'cnn' (parity, default) | 'cnn_legacy'
VIT_TRAIN_RECIPE = "vit"
SELECTION_METRIC = "auc_macro"  # checkpoint selection for baselines, recovery, KD students, controls

# ---------------------------------------------------------------------------
# Compression settings
# ---------------------------------------------------------------------------
PRUNE_RATIOS = [0.3, 0.5, 0.7]          # Section 3.6 (fraction of channels/units removed)
IMPORTANCE_LOSS = "task"                # FLAG: 'task' (CE/BCE) | 'activation' (legacy (act**2).mean())

# FLAG (Section 3.3): KD student initialization per family.
#   ViT: 'imagenet' (timm pretrained=True) | 'random'
#   CNN: 'imagenet_pruned' (the ImageNet-initialized, fine-tuned baseline structurally pruned to the
#        student width by L1 weight magnitude, data-free; no ImageNet weights exist at that width) | 'random'
KD_STUDENT_INIT = {"cnn": "imagenet_pruned", "vit": "imagenet"}

# Knowledge distillation: ONE setting for both architectures (loss = (1-a)*task + a*distill).
#   multiclass distill = KL(softmax(t/T) || softmax(s/T)) * T^2
#   multilabel distill = BCE(sigmoid(s/T), sigmoid(t/T)) * T^2   (per-label soft targets)
KD = dict(alpha_distill=0.5, temperature=4.0, multilabel_distill="bce_soft")
# LEGACY REPRODUCTION ONLY (--legacy_kd; outputs go to the *_repro roots): the old per-architecture
# values. Legacy CNN weighted CE by alpha=0.7 (i.e. distill 0.3), T=3; legacy ViT distill 0.7, T=4;
# both used MSE on logits for ChestMNIST.
KD_LEGACY = {"cnn": dict(alpha_distill=0.3, temperature=3.0, multilabel_distill="mse"),
             "vit": dict(alpha_distill=0.7, temperature=4.0, multilabel_distill="mse")}

# Hardware-friendly widths (shared/rounding.py). ViT embedding and MLP widths: multiples of 32 (also what
# torchao int4 needs: every Linear input divisible by int4_group_size). ResNet stage widths: multiples of 8.
# Attention heads are kept whole, at least one per layer.
WIDTH_MULTIPLE = dict(vit=32, cnn=8)

CNN_PRUNE = dict(
    importance_batches=50,        # batches used for channel importance per stage
    calib_epochs=1, calib_max_batches=150, calib_lr=3e-4,   # local per-stage calibration
    finetune_epochs=2, finetune_lr=1e-4,                     # short global fine-tune after KD (kd, pruning_kd)
    # Plain pruning (no KD): the ViT recovery budget and schedule (VIT_ONESHOT: AdamW, cosine, 10 epochs, best epoch kept)
    recovery_epochs=10, recovery_lr=1e-4, recovery_min_lr=1e-6, recovery_weight_decay=0.01,
    batch_sizes={"dermamnist": 32, "pathmnist": 16, "bloodmnist": 32, "chestmnist": 16},
)
# Same training budget and schedule as VIT_KD (AdamW, linear warmup + cosine, up to 50 epochs, early stopping);
# only the peak learning rate and the batch size (CNN_PRUNE.batch_sizes) are the ResNet's own.
CNN_KD = dict(epochs=50, lr=3e-4, min_lr=1e-6, weight_decay=0.01, warmup_epochs=3,
              early_stop_patience=10, max_batches=None)
CNN_KD_LEGACY = dict(epochs=2, lr=3e-4, max_batches=None)   # --legacy_kd only: Adam, constant lr, no early stopping
VIT_KD = dict(epochs=50, lr=5e-4, min_lr=1e-6, weight_decay=0.01, warmup_epochs=3,
              early_stop_patience=10, batch_size=64)
VIT_ONESHOT = dict(
    recovery_epochs=10, recovery_lr=1e-4, min_lr=1e-6, weight_decay=0.01,
    importance_batches=50, importance_chunk=8, gate_threshold=0.01, batch_size=64,
)

# Section 3.2 extra-training control ('baseline_ft'): the baseline fine-tuned for the same number of
# additional epochs as the compression pipelines of that family. 'auto' =
#   CNN: CNN_KD.epochs + CNN_PRUNE.finetune_epochs (the pruning_kd budget; per-stage calibration is
#        <1 epoch of partial training and is not counted), with the schedule and early stopping of CNN_KD
#   ViT: VIT_ONESHOT.recovery_epochs (the pruning budget; KD students are separate models whose
#        control is the student-architecture baseline)
EXTRA_FT = {"cnn": dict(epochs="auto", lr=CNN_PRUNE["finetune_lr"]),
            "vit": dict(epochs="auto", lr=VIT_ONESHOT["recovery_lr"])}

# Validation passes used for checkpoint selection are a real cost of compressing: they are counted in
# compression_energy_J by default (step '<method>_selection_eval') and ALSO reported on their own as
# selection_eval_energy_J. FLAG: False excludes them from compression_energy_J.
COUNT_VALIDATION_IN_COMPRESSION_ENERGY = True

# Legacy method names -> new names (for reading old results only).
LEGACY_METHOD_RENAME = {"regional_pruning": "pruning", "hybrid_pruning": "pruning_kd", "slim_kd": "kd",
                        "regional_pruning_fp16": "pruning+fp16", "hybrid_pruning_fp16": "pruning_kd+fp16",
                        "slim_kd_fp16": "kd+fp16", "quantization": "baseline+fp16",
                        "oneshot": "pruning", "knowledge_distillation": "kd-<student>"}

# ---------------------------------------------------------------------------
# Precision / backends
# ---------------------------------------------------------------------------
PRECISIONS = ["fp32", "fp16", "amp_fp16", "bf16", "int8", "int4"]
STORED_DTYPE = {"fp32": "float32", "amp_fp16": "float32", "fp16": "float16", "bf16": "bfloat16",
                "int8": "int8", "int4": "int4"}
BACKENDS = ["torch_eager", "tensorrt", "torch_cpu", "torchao_gpu", "simulated"]
# 'simulated' = fake-quantized weights run in fp32: an ACCURACY-ONLY what-if. It has no real speed, energy or
# size, so these artifacts are excluded from every benchmark, energy, parity and radar output.
ACCURACY_ONLY_BACKENDS = {"simulated"}

# Section 3.7: variants built by quantize.py for EVERY fp32 source model (baseline, baseline_ft, each
# pruned ratio, each KD student). (precision, backend, torchao_mode). Unavailable backends are skipped
# and recorded; TensorRT INT8 falls back to torch_cpu INT8.
VARIANTS = [
    ("fp16", "torch_eager", None), ("bf16", "torch_eager", None),
    ("fp32", "tensorrt", None), ("fp16", "tensorrt", None), ("int8", "tensorrt", None),
    ("fp32", "torch_cpu", None), ("int8", "torch_cpu", None),
]
# torchao quantizes nn.Linear only. That covers a ViT, but in ResNet-50 it is just the final layer, so torchao is
# ViT-only. "fp32" = unquantized, compiled with the SAME torch.compile mode and compiler settings: the
# reference for torchao int8/int4 speed, energy and parity. (int4 kernels need bf16 for everything else.)
TORCHAO_VARIANTS = [("fp32", "torchao_gpu", "fp32"), ("int8", "torchao_gpu", "int8wo"), ("int4", "torchao_gpu", "int4wo")]
SIMULATED_VARIANTS = [("int4", "simulated", "int4sim")]     # ResNet only: per-channel int4 weights, accuracy only
BUILD_TORCHAO = True              # FLAG: torchao GPU variants (skipped + recorded if torchao is unavailable)


def variants_for(family: str) -> list:
    """(precision, backend, mode) built for every fp32 source of a family ('resnet'/'cnn' or a ViT family)."""
    if family in ("resnet", "cnn"):
        return list(VARIANTS) + list(SIMULATED_VARIANTS)
    return list(VARIANTS) + (list(TORCHAO_VARIANTS) if BUILD_TORCHAO else [])


CALIB = dict(
    n_images=512,                 # drawn from the TRAINING split, never test
    batch_size=32,
    trt_calibrator="entropy",     # FLAG: 'entropy' | 'minmax' | 'percentile' (quantile below)
    trt_percentile=0.9999,
    cpu_engine="x86",             # torch.ao quantized engine (fbgemm-based)
)
# FLAG int8_mode: 'explicit' = Q/DQ nodes on every conv and linear layer (shared/qdq.py) | 'implicit' = the
# deprecated TensorRT calibrator, which decides by itself what becomes INT8.
TRT = dict(int8_mode="explicit", min_batch=1, opt_batch=32, max_batch=256, workspace_gb=4, onnx_opset=17,
           int8_allow_fp16=True)   # FLAG: INT8 engines may run non-quantizable layers in FP16 (trtexec --int8 --fp16)
TORCHAO = dict(int4_group_size=32, compile_mode="max-autotune")
VIT_CPU_INT8_MODE = "static"     # FLAG: 'static' (QuantWrapper per nn.Linear) | 'dynamic'; static falls back to dynamic

# Section 3.9 precision sweep order (each step uses the backend below; int8 = TensorRT, else torch_cpu)
SWEEP = [("fp32", "torch_eager"), ("fp16", "torch_eager"), ("bf16", "torch_eager"),
         ("int8", "tensorrt"), ("int4", "torchao_gpu"), ("int4", "simulated")]
# ^ int4: torchao for ViTs, simulated (accuracy only) for ResNet-50
NONINFERIORITY_MARGIN_AUC = 0.01   # 1 percentage point of macro AUC

# ---------------------------------------------------------------------------
# Energy measurement
# ---------------------------------------------------------------------------
ENERGY = dict(
    idle_seconds=30,              # idle power measured at session start
    power_sample_hz=50,           # used only if the NVML total-energy counter is unsupported (>= 20 Hz)
    telemetry_hz=1,
    codecarbon=True,              # secondary whole-machine estimate
    codecarbon_measure_power_secs=1,
    codecarbon_required=False,    # True: raise if CodeCarbon fails instead of recording the error
    # FLAG: None = online tracker (geolocates by IP at every window start); set e.g. "USA" (+ region
    # "virginia") to use OfflineEmissionsTracker with a fixed grid, avoiding per-window network calls.
    codecarbon_country_iso=None,
    codecarbon_region=None,
)

# ---------------------------------------------------------------------------
# Efficiency benchmark (Section 5, efficiency_bench.py)
# ---------------------------------------------------------------------------
EFFICIENCY = dict(
    # ---- what is measured: ONE uniform protocol for all four datasets (no tiers, no dataset subsets).
    # Each unique shape signature (layer shapes excluding the classification head + precision + backend)
    # is measured once and mapped to every (dataset, variant) that shares it (shared/signature.py).
    gpu_batch_sizes=[1, 8, 32, 128],          # model-only throughput
    gpu_energy_batch_sizes=[1, 32],           # NVML energy per image
    eager_runtime_modes=["amp_fp16"],         # also run fp32 torch_eager artifacts under autocast
    cpu_batch_sizes=[1, 8],                   # torch_cpu fp32/int8: timing AND energy, all physical cores
    static_mem_batch_sizes=[1, 32],
    profile_bs=32, profile_batches=50,        # one profiler trace per signature
    overhead_bs=32, overhead_images=2048,     # per dataset, baselines only: e2e + H2D on a fixed subset
    naive_num_workers=4,
    # ---- adaptive measurement
    warmup_window_s=1.0, warmup_tolerance=0.02, warmup_consecutive=3, warmup_cap_s=10.0,
    min_run_time_s=2.0,                       # torch.utils.benchmark blocked_autorange
    latency_iters=300,                        # bs=1 latency p50/p95
    energy_slice_s=1.0,                       # NVML energy counter read every slice
    energy_min_s=10.0, energy_step_s=5.0, energy_max_s=30.0,
    energy_ci_rel=0.02,                       # stop when 95% CI half-width of J/image <= 2% of the mean
    idle_refresh_min=60.0,                    # re-measure idle power every 60 min (nearest measurement used)
    cooldown_delta_C=5.0, cooldown_cap_s=60.0,  # wait until GPU temp <= session idle temp + 5 C
    repeats=3, extra_repeats=2, cv_threshold=0.03,   # +up to 2 fresh-process repeats if CV > 3%
    saturation_frac=0.95,
)
# Full reference protocol, used only by validate_protocol.py to check the adaptive one above.
EFFICIENCY_FULL = dict(warmup_cap_s=60.0, min_run_time_s=5.0, latency_iters=500, energy_fixed_s=60.0,
                       repeats=5, extra_repeats=0)
# validate_protocol.py: max allowed |difference| between protocols, and the fallback energy window
PROTOCOL_VALIDATION = dict(n_variants=10, max_diff_pct=3.0, fallback_energy_min_s=20.0,
                           head_check_max_diff_pct=1.0)

# ---------------------------------------------------------------------------
# Isolation experiment (isolation_experiment.py): what does compression itself change?
# ---------------------------------------------------------------------------
ISOLATION = dict(
    # FLAG: which datasets' models are measured. ResNet-50 shapes and all baselines are identical for every
    # dataset; only pruned ViTs differ slightly, so one dataset represents all of them.
    datasets=["pathmnist"],
    precisions={"tensorrt": ["fp32", "fp16", "int8"], "torch_eager": ["fp32", "fp16"],
                "torchao_gpu": ["fp32", "int8", "int4"], "torch_cpu": ["fp32", "int8"]},   # torch_cpu: only without a GPU
    batch_sizes=[1, 8, 32, 64, 128, 256],
    repeats=3,                                 # fresh processes
    window_min_s=3.0, window_step_s=2.0, window_max_s=9.0, slice_s=0.5, ci_rel=0.03,
    warmup_cap_s=5.0,
    pipeline_dataset="pathmnist",              # images fed by the DATA ONLY and END TO END pipelines
    pil_workers=[0, 2, 4, 8, 16],              # capped at the number of CPU threads
    pipeline_batch_size=64, pipeline_window_s=12.0,
    clock_core_fracs=[1.0, 0.75, 0.5], clock_batch_size=64, clock_settle_s=3.0,
    not_saturated_gain=0.05,                   # still gaining > 5% at the largest batch size
    fit_min_r2=0.98, fit_max_rel_resid=0.15,   # otherwise the linear fit is reported as poor and not used
    limit_ratio=1.25, limit_reach=0.85,        # rules for model-limited / data-limited / mixed
)

# ---------------------------------------------------------------------------
# Evaluation / statistics
# ---------------------------------------------------------------------------
EVAL_BATCH_SIZE = 64
N_BOOTSTRAP = 2000
CI_LEVEL = 0.95
DELONG = False                    # FLAG: also run per-class (OvR) / per-label paired DeLong tests

# ---------------------------------------------------------------------------
# Energy parity (Section 6, parity_analysis.py)
# ---------------------------------------------------------------------------
# predictions_to_energy_parity = compression_energy_J / (E_img(reference) - E_img(model)), with idle-subtracted
# NVML energy per image from efficiency_bench.py at the reference batch size, reference = the matched
# baseline at fp32 on the SAME backend (and seed). Denominator <= 0 -> "no parity".
PARITY = dict(
    ref_batch_size_gpu=32,        # FLAG: reference batch size for GPU backends (Section 6 default 32)
    ref_batch_size_cpu=8,         # torch_cpu is benchmarked at bs 1 and 8 only
    cpu_threads="physical",       # CPU rows: '1' or 'physical'
    energy_column="energy_per_image_J",   # idle-subtracted; 'energy_per_image_J_raw' for raw
    n_boot=2000,                  # bootstrap over repeat-level energy estimates (CI propagation)
)

# ---------------------------------------------------------------------------
# Impact analysis (Section 7, impact_analysis.py). Every volume is an explicit parameter.
# ---------------------------------------------------------------------------
IMPACT = dict(
    # US average grid intensity: EIA, 2023 U.S. electricity generation ~0.81 lb CO2/kWh = ~367 g/kWh.
    grid_intensity_g_per_kWh=367.0,
    price_usd_per_kWh=0.13,       # FLAG: electricity price (roughly the U.S. average commercial rate)
    # DALY damage factors: socioeconomic SCENARIO BOUNDS (not uncertainty intervals)
    daly_per_kg_co2={"low": 2.0e-7, "high": 6.2e-7},
    horizons_years=[1, 10],
    # Which dataset's measured energy per image stands for each clinical modality
    modality_dataset={"radiology": "chestmnist", "pathology": "pathmnist"},
    # Compression is done once and the model is deployed everywhere (False: once per center)
    compression_once_per_scenario=True,
    # Scenarios: images per CENTER per year for each modality, number of centers, models run per image.
    # The legacy notebook's 'AMC' used the single-center volumes x 220 centers while calling it one center;
    # both are listed here and labelled. Its 'TMC' applied 100k predictions x 10 models to BOTH radiology and
    # pathology (doubling the volume without saying so); here each modality's volume is explicit.
    scenarios=[
        dict(name="single_center", label="Single center (1 center)", centers=1, models_per_image=1,
             images_per_center_per_year={"radiology": 1_189_910, "pathology": 1_500_000}),
        dict(name="multi_center_220", label="220 centers (legacy 'AMC')", centers=220, models_per_image=1,
             images_per_center_per_year={"radiology": 1_189_910, "pathology": 1_500_000}),
        dict(name="national_6093", label="National: 6,093 centers x 100k images x 10 models (legacy 'TMC')",
             centers=6093, models_per_image=10,
             images_per_center_per_year={"radiology": 100_000, "pathology": 100_000}),
    ],
    figure_scenario="multi_center_220",
    figure_horizon_years=10,
)

# ---------------------------------------------------------------------------
# Figures and tables (Section 9, make_figures.py / make_paper_tables.py)
# ---------------------------------------------------------------------------
FIGURES = dict(
    font_size=10,                 # >= 10 pt at final size (figures are drawn at their final width)
    width_in=7.2,                 # double-column width
    formats=["pdf", "png"],
    dpi=300,
    radar_ratio=0.5,              # which prune ratio the radar shows
    radar_vit_arch="vit_base",    # ViT radar: this source arch and its KD students
    radar_batch_size_gpu=32,
    radar_batch_size_cpu=8,
    seed=42,
)

# ---------------------------------------------------------------------------
# Dry run
# ---------------------------------------------------------------------------
DRY_RUN_BATCHES = 2
DRY_RUN_IDLE_SECONDS = 2
DRY_RUN_EPOCHS = int(os.environ.get("MEDCOMP_DRY_EPOCHS", "1"))   # >1 only to test kill/resume
# MEDCOMP_TINY=1 (local tests only, dry runs only): 4-block narrow ResNet and 2-block ViTs without pretrained
# weights, so a whole-pipeline dry run finishes on a laptop CPU. Its outputs mean nothing.
TINY_MODELS = os.environ.get("MEDCOMP_TINY", "0") == "1"
# MEDCOMP_SYNTHETIC=1 substitutes small random arrays for missing datasets (local smoke tests only).
SYNTHETIC_DATA = os.environ.get("MEDCOMP_SYNTHETIC", "0") == "1"
if TINY_MODELS:                     # a smaller grid as well: every kind of job, few of each
    DATASETS = [d for d in DATASETS if d in ("bloodmnist", "chestmnist")]
    PRUNE_RATIOS = [0.5]
    VIT_ARCHS = ["vit_tiny_patch16_224", "vit_small_patch16_224"]
    VIT_KD_PAIRS = [("vit_small_patch16_224", "vit_tiny_patch16_224")]
    ISOLATION["datasets"], ISOLATION["pipeline_dataset"] = ["bloodmnist"], "bloodmnist"
SYNTHETIC_SIZES = {"train": 96, "val": 32, "test": 64}


def _suffix_roots(suffix: str) -> None:
    global RESULTS_ROOT, MODELS_ROOT, LOGS_ROOT
    RESULTS_ROOT = RESULTS_ROOT.parent / (RESULTS_ROOT.name + suffix)
    MODELS_ROOT = MODELS_ROOT.parent / (MODELS_ROOT.name + suffix)
    LOGS_ROOT = RESULTS_ROOT / "logs"


def enable_dry_run() -> None:
    """Redirect all outputs to *_dryrun roots so a --dry_run never mixes with real results."""
    if not RESULTS_ROOT.name.endswith("_dryrun"):
        _suffix_roots("_dryrun")


def enable_repro() -> None:
    """Legacy-reproduction runs (cnn_legacy recipe, --legacy_kd) write to *_repro roots only."""
    global CACHE_ROOT
    if "_repro" not in RESULTS_ROOT.name:
        _suffix_roots("_repro")
        CACHE_ROOT = CACHE_ROOT.parent / (CACHE_ROOT.name + "_repro")   # legacy data -> separate caches


# ---------------------------------------------------------------------------
# LEGACY paths: read ONLY by the optional tools/export_weights_only.py and tools/legacy_repro_check.py.
# The guard below also refuses any write under them. They exist only where the original runs were made
# (the old server: /home/arihangupta/Pruning/dinov2/Pruning); set MEDCOMP_LEGACY_ROOT to use them.
# ---------------------------------------------------------------------------
LEGACY_ROOT = Path(os.environ.get("MEDCOMP_LEGACY_ROOT", ROOT))
LEGACY_DATASETS_BALANCED = LEGACY_ROOT / "datasets_balanced"        # blood/derma/path .npz
LEGACY_DATASETS_NPY = LEGACY_ROOT / "datasets_npy"                  # chestmnist_224/*.npy
LEGACY_DATASETS_RAW = LEGACY_ROOT / "datasets_raw"
LEGACY_CNN_BASELINES = LEGACY_ROOT / "PruneAndTrain/CNN/CNN_exp1"
LEGACY_CNN_PRUNED = LEGACY_ROOT / "PruneAndTrain/CNN/CNN_pruned_models"
LEGACY_CNN_TIMING = LEGACY_ROOT / "PruneAndTrain/CNN/timing_exps"
LEGACY_CNN_BOOTSTRAP = LEGACY_ROOT / "PruneAndTrain/CNN/bootstrap_ci_results"
LEGACY_VIT_BASELINES = LEGACY_ROOT / "PruneAndTrain/Vision/new_baseline"
LEGACY_VIT_PRUNED = LEGACY_ROOT / "PruneAndTrain/Vision/rerun/pruned_models"
LEGACY_VIT_BENCH = LEGACY_ROOT / "PruneAndTrain/Vision/rerun/benchmarking_results"
LEGACY_VIT_BOOTSTRAP = LEGACY_ROOT / "PruneAndTrain/Vision/rerun/bootstrap_ci_results"
LEGACY_ROOTS = [
    LEGACY_DATASETS_BALANCED, LEGACY_DATASETS_NPY, LEGACY_DATASETS_RAW,
    LEGACY_CNN_BASELINES, LEGACY_CNN_PRUNED, LEGACY_CNN_TIMING, LEGACY_CNN_BOOTSTRAP,
    LEGACY_VIT_BASELINES, LEGACY_VIT_PRUNED, LEGACY_VIT_BENCH, LEGACY_VIT_BOOTSTRAP,
]
LEGACY_EXPORT_ROOT = ROOT / "legacy_export_v2"   # tools/export_weights_only.py output; never read by the pipeline
LEGACY_DATASET_SOURCES = {   # what the legacy runs trained on (legacy_repro_check.py only)
    "bloodmnist": ("npz", LEGACY_DATASETS_BALANCED / "bloodmnist_224.npz"),
    "dermamnist": ("npz", LEGACY_DATASETS_BALANCED / "dermamnist_224.npz"),
    "pathmnist": ("npz", LEGACY_DATASETS_BALANCED / "pathmnist_224.npz"),
    "chestmnist": ("npy_dir", LEGACY_DATASETS_NPY / "chestmnist_224"),
}


def assert_new_output_path(path) -> Path:
    """Refuse to write inside any legacy root. Call before every save."""
    p = Path(path).resolve() if Path(path).exists() else Path(os.path.abspath(path))
    for legacy in LEGACY_ROOTS:
        lp = Path(os.path.abspath(legacy))
        if p == lp or lp in p.parents:
            raise PermissionError(
                f"Refusing to write to legacy location {p} (under {lp}). "
                f"New outputs must go under {RESULTS_ROOT} or {MODELS_ROOT}.")
    return p


def as_dict() -> dict:
    """Snapshot of the config for meta.json / env.json."""
    out = {}
    for k, v in globals().items():
        if k.isupper():
            out[k] = str(v) if isinstance(v, Path) else (
                [str(x) for x in v] if isinstance(v, list) and v and isinstance(v[0], Path) else v)
    for k in ("DATASET_SOURCES", "LEGACY_DATASET_SOURCES"):
        out[k] = {n: [a, str(b)] for n, (a, b) in globals()[k].items()}
    out["MULTI_LABEL_DATASETS"] = sorted(MULTI_LABEL_DATASETS)
    return out
