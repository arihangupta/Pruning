# CHANGES

What changed relative to the original scripts (now in `legacy/`, byte-identical to the last commit
before this work) and why. Section numbers refer to the review. What to rerun: [RERUN_PLAN.md](RERUN_PLAN.md).

## AWS pipeline (latest)

**Quantization**
- TensorRT INT8 now uses explicit Q/DQ on every conv and linear layer (`shared/qdq.py`). The implicit calibrator is deprecated and leaves
  some layers in FP32. `TRT["int8_mode"]="implicit"` restores it.
- ResNet-50: torchao rows removed (it only quantizes the final layer). New `int4 (simulated)`: accuracy only, backend `simulated`, refused by
  every speed, energy and parity output.
- ViT: torchao int8/int4 plus an fp32 reference with the same compile mode. A skipped linear layer raises `LayerSkippedError`.
- Every `meta.json` has `layer_precision`, `weight_pct_by_precision` and `config`. For TensorRT the precisions come from the engine inspector.
- Test logits are stored next to each artifact, so results rows, bootstrap and sweep share one pass over the test set.

**Pruning**: `shared/rounding.py` rounds ViT widths to 32 and ResNet-50 widths to 8, the same for pruning, pruning_kd and the KD student. Tables show the
target ratio, achieved unit ratio and parameter reduction.

**New:** `isolation_experiment.py` (stage 11), `run_all.py` + `runner/` (16 stages, state, error report, GPU check), `shared/resume.py` (epoch checkpoints),
`setup_aws.sh`, `requirements-aws*.txt`, `tools/make_code_zip.py`, `tests/`, `AWS_RUN.md`.

**Other:** TensorRT rows report real device memory. Energy summaries include memory-controller use and clocks. ChestMNIST accuracy is one metric
everywhere, the mean per-label accuracy (MedMNIST's definition). One failing model no longer stops a benchmark: it is logged, the
rest is measured, and the script exits with an error.

**Choices to know about**
- The isolation experiment uses the PathMNIST models only (`ISOLATION["datasets"]`): shapes are the same for every dataset except pruned ViTs.
- INT8 TensorRT engines may run non-quantizable layers in FP16 (`TRT["int8_allow_fp16"]`).
- If training is interrupted, the energy of the unfinished epoch is not counted. `meta.json` lists `resumed_at`.
- TensorRT memory hardly depends on the batch size used, because an engine reserves memory for its maximum batch (256).

## Findings that invalidate legacy results

1. **Layer4-only freezing bug: this invalidates ALL legacy CNN pruning and KD accuracy results**
   (`regional_pruning`, `hybrid_pruning`, `slim_kd` and their `_fp16` variants). In the legacy
   `CNN_pruning.py` the per-stage calibration froze every parameter outside the stage being calibrated
   and never unfroze them. Calibration ends at layer4, so the global fine-tune and the KD epochs that
   followed trained only layer4 (plus whatever was left trainable), not the whole network. Every legacy
   CNN pruned or distilled model is therefore under-trained relative to its description, and its
   accuracy and compression energy cannot be used. Fixed: `calibrate_stage` restores `requires_grad`
   for all parameters when it finishes, and the global stages assert that every parameter is trainable.
2. **The CNN and ViT KD settings differed** (CNN: `KD_ALPHA = 0.7` weighted the *task* loss, so the
   distillation weight was 0.3, T = 3; ViT: alpha 0.7 on the *distillation* loss, T = 4; both used MSE on
   logits for ChestMNIST). That made KD results incomparable across architectures. Now one setting is used
   for both: `config.KD = {alpha_distill: 0.5, temperature: 4, multilabel_distill: "bce_soft"}`, with
   `loss = (1 - alpha_distill) * task + alpha_distill * distill`. The old values exist only as
   `config.KD_LEGACY`, used by `--legacy_kd` (which writes to the `*_repro` roots). Every KD model's
   meta.json records `kd = {alpha_distill, temperature, multilabel_distill, settings, epochs, lr}`.
   **All KD and pruning_kd models (CNN and ViT) must be retrained.**
3. **The ViT one-shot threshold pruned k+1 units, plus any ties.** It now removes exactly k (asserted).
4. **KD "sparsity" labels were guesses.** The ViT KD students were labelled 33% / 67%; the measured
   parameter reductions are ~74% (Base→Small) and ~93% (Base→Tiny). Quantization was labelled
   "sparsity 50%", and the one-shot comment said 40% while the code used 0.5. All replaced by measured
   fields (`params`, `param_reduction_pct`, `weight_bytes`, `flops`, `target_prune_ratio`).
5. **PathMNIST was a trimmed, class-balanced subset**, not the official dataset. The legacy
   `datasets_balanced/*.npz` files cannot be traced to a script that reproduces them (`class_balance.py`
   as written does not produce them). The pipeline now uses the full official splits for all four datasets
   (PathMNIST n = 89,996 / 10,004 / 7,180), built by `build_datasets.py`.
6. **LayerNorm eps mismatch.** Legacy pruned ViTs used 1e-5, timm uses 1e-6. New models use 1e-6.
7. **Pruning a ViT's embedding dimension cannot preserve its outputs exactly**, because LayerNorm
   statistics change. Head and MLP pruning is exact (tested); recovery fine-tuning absorbs the rest. This
   is documented in `ViT_pruning.py`.
8. **Measurement bugs (Section 2)** affected every legacy timing, energy, size and bootstrap number. See
   the per-file notes below.

## Repository layout

* `legacy/`: every original script and notebook, unchanged: `legacy/scripts/cnn_pipeline/*`,
  `legacy/scripts/ViT_pipeline/*`, `legacy/scripts/Data_acquisition/*` (including `class_balance.py` and
  `LargeMnist.py`, which are no longer part of the pipeline), the notebooks `DALY_vis.ipynb`,
  `visuals_CNN.ipynb`, `visuals_Vision.ipynb`, and `legacy/GPUvsCPU/`. **Why:** the new pipeline must be
  self-contained (it never imports from `legacy/` and never reads legacy data, checkpoints or results).
  The only exceptions are the three clearly marked OPTIONAL tools in `scripts/tools/`.
* Retired: `CNN_benchmarking.py`, `ViT_benchmarking.py` (replaced by `efficiency_bench.py`) and
  `CNN_bootstrap_ci.py`, `ViT_bootstrap_ci.py` (replaced by `bootstrap_eval.py`). The CNN and ViT copies were
  ~1,000 nearly identical lines each. You confirmed this consolidation.
* The pipeline only ever sees its own outputs. Since everything is retrained, the earlier logic that
  preferred new artifacts over legacy exports is gone (`artifacts.iter_artifacts` reads `MODELS_ROOT` only).
* New: `README.md`, `requirements.txt`, `requirements-gpu-optional.txt`, `.gitignore`.

## Shared modules (`scripts/shared/`)

| file | change and reason |
|---|---|
| `config.py` | **New.** All paths, seeds (`TRAIN_SEEDS = [42]`), datasets, hyperparameters and FLAGs, so no script hard-codes any of them (ground rules). `ROOT` defaults to the git checkout (`MEDCOMP_ROOT` overrides), so a fresh clone on the AWS instance runs with no configuration. Legacy paths are under `MEDCOMP_LEGACY_ROOT` and used only by the optional tools. `assert_new_output_path` refuses writes inside legacy folders. `enable_dry_run()` / `enable_repro()` redirect every output root. |
| `data.py` | **New** (1.2). Memory-mapped `.npy` loading for every dataset (compressed `.npz` cannot be memory-mapped, which caused the original PathMNIST out-of-memory error). Cached uint8 test tensor with normalization on the GPU, used for evaluation and end-to-end timing. The PIL loader is kept for training and for the labelled `naive_pipeline` column. Calibration sets come from the training split only. |
| `metrics.py` | **New** (1.3, 2.2). One metric path for every script: macro one-vs-rest AUC (primary), weighted AUC, accuracy, macro F1; multilabel per-label AUC, exact match, Hamming accuracy. Legacy benchmarking/bootstrap used *weighted* AUC while training used macro. Non-finite outputs raise instead of being skipped (2.8). Matches sklearn exactly (tested). |
| `models.py` | **New.** ResNet-50 with prunable stage widths (`infer_stage_planes`), the deployable pruned ViT, and `create_timm_pretrained`, which pins the ImageNet checkpoint (`config.VIT_PRETRAINED_TAG = "augreg_in21k_ft_in1k"`). timm 0.9 changed the default behind `vit_base_patch16_224` (augreg → augreg2), so the pin keeps every timm version on the same weights; the tag and timm version are recorded in meta.json. |
| `artifacts.py` | **New** (3.8, 2.1, 2.6, 2.7). One folder per model with `meta.json`: full model id, measured params / weight bytes in the stored dtype / FLOPs (FlopCounterMode; torchprofile fallback on torch < 2.1, recorded as `flops_tool`), provenance, git commit, torch and timm versions, compression steps and energy. Weights-only saving; training state goes to `_trainstate/`. `references()` defines what each model is compared against: its own baseline; KD students also the student-architecture baseline; variants their fp32 source. |
| `backends.py` | **New** (1.4, 2.5). `load(artifact_dir)` returns a callable with `.device`, `.precision`, `.backend_name` for torch_eager (fp32/fp16/amp_fp16/bf16), TensorRT (fp32/fp16/int8 via ONNX, INT8 entropy calibration on 512 training images, engines serialized), torch_cpu (fp32; INT8 via FX static PTQ for CNN, Linear-only static→dynamic for ViT), and optional torchao_gpu. If TensorRT is missing, GPU INT8 falls back to CPU INT8 with a warning, and the backend actually used plus `fallback_reason` is recorded. `build_variant` loads the model and calibration data *before* the energy window and writes files after it, so only calibration + conversion is measured. |
| `quantize.py` | **New** (3.7). Builds the precision variants of any fp32 model; used by both pruning pipelines and by `scripts/quantize.py`. Writes a status row (ok / skipped / error and the reason) for every requested variant. |
| `energy.py` | **New** (1.5, 2.3, 2.4). NVML total-energy delta (≥ 20 Hz power integration if unsupported), 30 s idle baseline, energy raw and idle-subtracted, RAPL CPU energy where readable, CodeCarbon as a secondary estimate (tracking mode logged; errors recorded rather than turned into a silent NaN), 1 Hz telemetry with throttling flags. `EnergyWindow` asserts windows never nest. `CompressionLedger` sums a model's compression steps. |
| `train.py` | **New** (3.1). Shared baseline training: AdamW, linear warmup + cosine, early stopping, best-validation checkpoint on macro AUC. One energy window per epoch, validation outside. Recipe `cnn_legacy` reproduces the old CNN script (Adam 1e-3, constant LR, final epoch) for the reproduction check only. |
| `kd.py` | **New.** The unified distillation loss: KL × T² for multiclass; for multilabel, BCE between the student's logits/T and the teacher's sigmoid(logits/T), × T². The same loss for CNN and ViT. Non-finite loss raises. |
| `bootstrap.py` | **New** (4.1, 4.2). Evaluates each model through its real backend in its own spawned subprocess (an OOM kill takes out one model; retries with half the resamples). Caches `preds/<ds>/<model_id>.npz`, so reruns resume. Resample *b* uses the same indices for every model on a dataset, which makes the differences paired. Paired CIs and p-values vs. references, Holm per dataset × metric, optional DeLong per class or label, mean ± SD across seeds. |
| `stats.py` | **New** (1.6, 4.3). Mean / SD / t-interval, median / IQR, CV, Welch's t-test, Holm, paired DeLong. The median-of-3 bootstrap and the Wilcoxon test on n = 3 are gone. |

## Pipeline scripts

### `cnn_pipeline/CNN_train.py`
* Thin wrapper over `train.fit` / `train.save_baseline`. Default recipe `cnn` = the parity recipe shared with
  ViT (3.1); `--recipe cnn_legacy` only for the reproduction check. **Why:** the legacy CNN used Adam 1e-3
  with a constant LR and saved the last epoch, while ViT used AdamW + cosine with best-val selection, which
  confounded the CNN-vs-ViT comparison.
* Weights-only artifact plus a separate train state (2.1). `--seeds`, `--dry_run`.

### `cnn_pipeline/CNN_pruning.py`
* Methods renamed (3.5): `regional_pruning` → `pruning`, `hybrid_pruning` → `pruning_kd`, `slim_kd` → `kd`;
  the old name is kept in meta.json as `legacy_method` (full map: `config.LEGACY_METHOD_RENAME`).
* Ratio sweep `PRUNE_RATIOS = [0.3, 0.5, 0.7]`, outputs keyed by ratio (3.6).
* **Layer4 bug fixed** (see Findings 1).
* Channel importance (3.4): `IMPORTANCE_LOSS = "task"` (CE/BCE gradient × activation, default) or
  `"activation"`. It is computed in eval mode, so BatchNorm running statistics are never changed (asserted).
  A comment explains channel grouping: the bottleneck's conv1/conv2 widths are pruned and residual widths kept.
* Student initialization (3.3): `KD_STUDENT_INIT["cnn"] = "imagenet_pruned"` (default). The student starts
  from the ImageNet ResNet-50 structurally pruned to the student widths by data-free L1 norm (`"random"` is
  the alternative). Recorded in meta.json as `student_init` and `student_init_criterion`.
* Unified KD settings via `kd.kd_loss` (Findings 2). `--legacy_kd` reproduces the old values into `*_repro`.
* KD training budget: `kd` and `pruning_kd` use the ViT KD recipe (AdamW, 3 warmup epochs + cosine, gradient clipping, up to 50 epochs,
  early stopping after 10 epochs without improvement) instead of 2 epochs at a constant learning rate. Only the peak learning
  rate (3e-4) and the batch size stay ResNet-specific. `--legacy_kd` keeps the 2 epochs (`CNN_KD_LEGACY`).
* Extra-training control `baseline_ft` (3.2): the baseline fine-tuned for up to `CNN_KD.epochs + finetune_epochs` = 52 epochs with
  the same schedule and early stopping (= the pruning_kd budget). Plain `pruning` gets the ViT recovery
  recipe after its calibration (AdamW, cosine, 10 epochs, best epoch kept) instead of 2 epochs. pruning vs pruning_kd still
  differs in training length (10 vs up to 52 epochs) as well as in distillation.
* Energy windows (2.4) cover only compression compute (importance, pruning, calibration, fine-tune and KD
  epochs, student initialization). Validation used to pick checkpoints is measured in its own ledger and
  **counted in `compression_energy_J` by default** (step `<method>_selection_eval`), because it is a real
  cost of compressing. It is always reported separately too (`selection_eval_energy_J`, `_raw`, `_wall_s`,
  `selection_eval_counted`); `COUNT_VALIDATION_IN_COMPRESSION_ENERGY = False` excludes it. Test evaluation,
  FLOP counting and saving happen outside every window.
* Precision variants for every source model through `shared/quantize.py` (3.7); `--variants` selects a subset.

### `ViT_pipeline/ViT_imgnet_train.py`
* Thin wrapper over `train.fit` / `save_baseline`. **Why:** the legacy script saved optimizer and scheduler
  state inside the deployable `.pth` (ViT-Base reported ~982 MB instead of ~344 MB; 2.1).
* Pinned pretrained weights (`models.create_timm_pretrained`); `--archs` accepts `tiny small base` or full timm names.

### `ViT_pipeline/ViT_pruning.py`
* One-shot pruning: exactly k units removed (Findings 3); ratio sweep; deployable model conversion asserts binary gates.
* KD (`kd-<student>` chains): unified settings, student initialized from `KD_STUDENT_INIT["vit"] = "imagenet"`
  (pinned timm weights, recorded as `student_init_weights`); the KD window no longer contains teacher
  evaluation or the nested baseline-energy runs (2.4). KD pairs run only when teacher and student are both
  in `--archs`.
* New `baseline_ft` control: the baseline fine-tuned for `VIT_ONESHOT.recovery_epochs` (3.2).
* Downloads and pretrained-weight loading happen before any window; `time.sleep(2)` is gone from the
  quantization window (2.4). Precision variants via `shared/quantize.py`.

### `quantize.py` (new entry point)
Builds or rebuilds variants for chosen models (`--models`, `--variants prec:backend`, `--torchao`).
Writes `results_v2/quantization/<ds>_variant_status.csv` and `<ds>_variants.csv`.

### `quantization_sweep.py` (new, 3.9)
fp32 → fp16 → bf16 (eager) → int8 (TensorRT, or CPU INT8 if TensorRT is missing) → int4 (torchao) for every
fp32 source. Deltas use paired bootstrap CIs from the cached `bootstrap_eval` predictions. A precision is
non-inferior if the lower CI bound of Δ macro AUC exceeds −`NONINFERIORITY_MARGIN_AUC` (1 pp). The summary
reports the most aggressive non-inferior precision per model.

### `bootstrap_eval.py` (new, replaces both `*_bootstrap_ci.py`; Section 4)
Real backends, never timed; 2000 resamples; subprocess isolation with OOM retry (needed for ChestMNIST and,
now, full PathMNIST); paired tests vs. references with Holm; `--delong`; mean ± SD across seeds.
**Why:** legacy rebuilt fp32 modules and ran "amp" instead of the real INT8/FP16 model, used weighted AUC,
and pooled models.

### `efficiency_bench.py` (new, replaces both `*_benchmarking.py`; Section 5, then the efficient protocol)
The first version followed Section 5 literally: a 60 s energy window at 6 batch sizes, 5 repeats, every
variant in every dataset (≈ 560 GPU-hours). It was replaced by one uniform, deduplicated, adaptive protocol
(~32 GPU-hours; counts and estimates in RERUN_PLAN, paper text in `methods_benchmark.md`):
* **Signature deduplication** (`shared/signature.py`, new). Signature = hash of every layer shape except the
  classification head (found by building the architecture with two class counts) + precision + backend.
  Each unique signature is measured once, on its representative (first dataset in config order). The rows
  are then mapped to every (dataset, variant) sharing it; every row carries `signature`,
  `measured_on_dataset`, `measured_model_id` and `mapped`. `validate_protocol.py` checks that a 7- vs
  14-class head changes latency and energy by < 1%.
* **One protocol for all four datasets**, no tiers and no dataset or backend filters:
  - static metrics (params, weight bytes and FLOPs from each variant's meta; peak memory at bs 1 and 32 per signature);
  - throughput at bs 1/8/32/128; bs 1 latency p50/p95;
  - NVML energy at bs 1 and 32;
  - torch_cpu fp32/int8 at bs 1 and 8 on all physical cores;
  - one profiler trace per signature (50 batches, bs 32);
  - per dataset, fp32 baselines only: end-to-end throughput and H2D on a fixed 2,048-image subset.

  Dropped: compiled mode, bs 64/256, the CPU thread sweep, the naive PIL-pipeline column and the
  `--family/--models/--backends/--precisions/--chains/--archs/--energy_bs/--compiled` options.
  `amp_fp16` (autocast on each fp32 torch_eager model) is now measured as its own row.
* **Adaptive measurement:**
  - Warmup stops when 3 consecutive 1 s windows agree within 2% (cap 10 s).
  - Timing uses `torch.utils.benchmark` `blocked_autorange(min_run_time=2)`; latency uses ≥ 300 iterations.
  - Energy is read from the NVML counter in 1 s slices (`energy.sliced_energy`, new). The window runs for
    10 s and is extended in 5 s steps until the 95% CI half-width of J/image is ≤ 2%, cap 30 s. The window
    length, slice count and achieved precision are recorded.
  - Idle power is measured for 30 s at each process start and re-measured every 60 min; the analysis
    subtracts the nearest idle measurement (`idle_W_nearest`, `idle_age_min`).
  - Repeats: 3 fresh processes, randomized order seeded per repeat, plus up to 2 more for signatures with CV > 3%.
* **Dead time removed:**
  - A temperature-based cooldown (≤ idle temperature + 5 °C, cap 60 s) replaces fixed sleeps.
  - `--prepare` builds every TensorRT engine, INT8 calibration and torchao variant before any timing,
    and writes `signatures.csv`.
* **Resumability:** each measurement row is appended to `measurements/<kind>.jsonl` and flushed immediately.
  A restart skips completed (signature, kind, batch size, repeat) units, and a row cut short by a crash is
  ignored and re-measured.
* `--plan` prints the variant / signature counts and the GPU-hour estimate (`--plan_from_config` before any
  model exists).
* Kept from Section 5:
  - model-only timing with pre-allocated inputs and no dataloader;
  - hygiene (other-GPU-process check, `--lock_clocks`);
  - fairness rules (comparisons within a backend; cross-backend labelled) with Welch + Holm per dataset;
  - CodeCarbon (now only at the parity reference bs in repeat 0) and env.json.

  Comparisons between two variants that share a signature are flagged `same_signature`.
* **Consequence for parity:** a variant that shares its reference's signature (e.g. `baseline_ft` vs
  `baseline`, both fp32) has exactly the same energy per image, so `parity_analysis.py` reports
  "no parity". That is correct: the same architecture costs the same per prediction.

### `validate_protocol.py` (new)
1. Head-size check: 7 vs 14 classes on each baseline architecture, measured alternately, < 1%.
2. ~10 signatures chosen from smallest to largest, covering CNN and ViT and fp32/fp16/int8. They are run
   with both the adaptive and the full protocol (60 s fixed windows, 5 repeats) in fresh processes.
3. It reports the per-variant % difference in throughput, latency and energy per image, plus the max and
   mean absolute difference.
4. If any metric differs by > 3%, the energy minimum window is raised to 20 s and validation runs again.
   The chosen window goes to `protocol_validation.json`, which the main benchmark reads.

### `shared/config.py`
`EFFICIENCY` was rewritten for the protocol above. Also added: `EFFICIENCY_FULL` (the reference protocol)
and `PROTOCOL_VALIDATION`. `BUILD_TORCHAO` now defaults to True: torchao int8/int4 are part of the GPU
protocol, and they are skipped and recorded if torchao is not installed.

### `data_pipeline/build_datasets.py` (new; replaces `MNIST.py`, `ChestMnist.py`, `LargeMnist.py`, `class_balance.py`)
Downloads the official MedMNIST 224 files (URL and MD5 from `medmnist.INFO`), streams each split out of the
`.npz` one array at a time into an uncompressed `.npy` (so memory stays flat), and writes `manifest.json`
(URL, MD5, shapes, dtypes, sha256, `trimmed: false`, `class_balanced: false`). **Blood and Derma now come
directly from MedMNIST**, not from `datasets_balanced/`. No trimming or balancing anywhere in the active pipeline.

### `data_pipeline/dataset_stats.py` (new; replaces `checkBalance.py`)
Table 1 from the data actually used: per-split n, class counts, imbalance ratio, Shannon equitability,
ChestMNIST per-label prevalence and no-finding fraction.

### `parity_analysis.py` (new; replaces the legacy break-even estimates; Section 6)
`predictions_to_energy_parity = compression_energy_J / (E_img(reference) − E_img(model))`, with idle-subtracted
NVML energy per image from `efficiency_bench.py` at bs 32 (`config.PARITY`; torch_cpu at bs 8), against the matched
fp32 baseline on the same backend. Denominator ≤ 0 → "no parity". CIs come from a bootstrap over the repeat-level
energy estimates, paired by repeat. Resamples without parity count as +inf, so an upper bound can be inf. All chains
are included, including INT8 and the combinations (prune+int8, kd+int8). An `_incremental` variant subtracts the
reference's own compression energy (e.g. the FP32 TensorRT engine build). **Why:** the legacy break-even numbers used
100-batch quick estimates measured inside contaminated windows.

### `impact_analysis.py` (new; replaces `DALY_vis.ipynb`; Section 7)
Reads per-image and compression energy from `results_v2/parity/parity.csv`; nothing measured is hard-coded.
Fixes the notebook's errors:
* **The "AMC" scenario was mislabelled.** It multiplied single-center volumes by 220 centers but was described as
  one center. Now there are separate `single_center` and `multi_center_220` scenarios.
* **The national scenario doubled its volume without saying so.** It applied 100k × 10 models to both radiology
  and pathology. Each modality's volume is now an explicit parameter in `config.IMPACT`, and results are reported
  per modality and combined.
* **The time horizon is explicit:** per year and over 10 years.

Outputs kWh, kg CO2 (U.S.-average grid intensity, configurable, plus the CodeCarbon intensity from env.json),
electricity cost, and DALYs at 2.0e-7 and 6.2e-7 DALY/kg CO2. The two DALY factors are labelled as socioeconomic
scenario bounds, not uncertainty. Each output is given for the model, its reference, the gross saving, and the
net saving (minus compression energy). The output is one figure with no embedded tables, plus a CSV.

### `make_figures.py` (new; replaces the plotting in `visuals_CNN.ipynb` / `visuals_Vision.ipynb`; Section 9.1)
* **Radar normalization fixed.** Energy, latency, memory and size now use `min/value`, and AUC and throughput
  `value/max`, so higher is better on every axis. The legacy `value/max` for energy, RAM and size did the opposite.
* **One panel per backend × precision,** titled with batch size, precision and backend. INT8 and combination
  series are included.
* **Parity plots** are labelled "Predictions to energy parity" vs. "Compression energy (kJ)".
* **No embedded tables, and fonts ≥ 10 pt.** Figures are drawn at their final 7.2 in width.

### `make_paper_tables.py` (new; Section 9.2)
* **Main results** per dataset × model: accuracy and macro AUC with CI; Δ vs. matched baseline with CI and Holm p
  (KD students also vs. the student-architecture baseline); params, weight MB, GFLOPs; saturation and bs-32
  throughput; bs-1 latency p50/p95; peak memory; energy per image (mean and CI); compression energy; parity.
* **Methods configuration table:** every compression setting actually used, read from meta.json where it is
  recorded and from config otherwise (the source column says which), plus hardware/software from env.json.
* **Precision-sweep table** (from Section 3.9).
* Everything is written as CSV and markdown.

### Shared additions
* `shared/results.py`: the readers and the reference-matching rule shared by the four analysis scripts.
* `shared/plotting.py`: common figure style.

### Data provenance (Section 8)
* **8.1:** `build_datasets.py` builds all four datasets from the official files. Its manifest records, per dataset,
  what the legacy runs used instead (`replaces_legacy`), including that the legacy PathMNIST test split was
  class-balanced and subsampled. How the legacy blood/derma files were made was never recorded;
  `tools/verify_medmnist_copies.py` tests whether they equal the official files. The unused OCTMNIST/TissueMNIST
  paths exist only in `legacy/scripts/Data_acquisition/{LargeMnist.py, class_balance.py}`, not in the pipeline.
* **8.2: not fixed in place, on purpose.** `legacy/scripts/Data_acquisition/class_balance.py` has an infinite loop:
  when a split holds fewer images than `n_keep`, every class reaches capacity and the deficit-redistribution
  `while deficit > 0` loop never ends. Per your instruction that legacy scripts stay unchanged, the file was moved
  as is. The active pipeline does no balancing at all, so the loop cannot be reached.

### `tools/` (new)
* `gpu_smoke_test.py`: run first on the GPU instance. Every pipeline in `--dry_run` on real data with real
  pretrained weights, one FP16 and one INT8 conversion (TensorRT if installed), NVML energy > 0 and a working
  idle measurement, compression energy > 0 in meta.json. Saves `pip freeze` and `nvidia-smi` output.
* `legacy_repro_check.py` (OPTIONAL, reads legacy files): (A) the saved legacy CNN baseline result vs.
  (B) the legacy checkpoint re-evaluated by the new code vs. (C) a retrain with `--recipe cnn_legacy`, within
  tolerances (|ΔAUC| ≤ 0.01, |Δacc| ≤ 0.02). Confirms the refactor did not change behaviour.
* `verify_medmnist_copies.py` (OPTIONAL, reads legacy files): compares `datasets_balanced/{blood,derma}mnist_224.npz`
  with the official arrays array-by-array (shape, dtype, values, sha256; if they differ, per-image subset
  and class-count analysis).
* `export_weights_only.py` (OPTIONAL, moved from `scripts/`): strips optimizer state from legacy checkpoints
  (`weights_only=True`; `--trust_legacy_pickles` for your own files, as you confirmed) into `legacy_export_v2/`,
  which nothing in the pipeline reads.

## Compatibility

* Minimum versions are inferred, because the original environment was not recorded:
  - Python ≥ 3.8;
  - torch ≥ 1.13, needed for `torch.load(weights_only=...)`, which the legacy scripts already used. torch ≥ 2.1 is recommended; on older torch, FLOPs fall back to torchprofile;
  - torchvision ≥ 0.13 (`ResNet50_Weights`, as legacy);
  - timm ≥ 0.6;
  - medmnist ≥ 3.0, which introduced the 224 files.
* The legacy code never used TensorRT or torchao, so there is no original version of either to match.
  TensorRT ≥ 8.6 and 10.x are supported (version differences handled in `backends.py`); torchao needs torch ≥ 2.3.
* Exact versions are recorded at run time: every meta.json (`torch_version`, `timm_version`, git commit),
  `results_v2/efficiency/env.json`, and the smoke test's `pip_freeze.txt`.
* Tested locally on CPU only, with synthetic data, torch 2.8 and timm 1.0: every entry point in `--dry_run`.
  Not tested: anything that needs a GPU (NVML, TensorRT, torchao, CUDA timing) or the network (pretrained
  downloads were replaced by random-init stand-ins). `gpu_smoke_test.py` covers those on the instance.
