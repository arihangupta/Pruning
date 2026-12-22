# Compression of medical-image classifiers: accuracy vs. efficiency vs. energy

Benchmarks reduced precision (FP16 / BF16 / INT8 / INT4), structured pruning and knowledge distillation
for ResNet-50 and timm ViT-Tiny/Small/Base on MedMNIST BloodMNIST, DermaMNIST, PathMNIST (multiclass)
and ChestMNIST (14-label multi-label), all at 224×224.

* What changed relative to the original scripts, and why: [CHANGES.md](CHANGES.md)
* What to rerun, in which order, how long it takes, and how to set up the AWS GPU instance: [RERUN_PLAN.md](RERUN_PLAN.md)
* Methods text for the efficiency benchmark (draft for the paper): [methods_benchmark.md](methods_benchmark.md)

## Run everything

On AWS: follow [AWS_RUN.md](AWS_RUN.md). `scripts/run_all.py` runs all 16 stages unattended and can be stopped and resumed at any point.

Test on a laptop without a GPU (random images, tiny models; the numbers mean nothing):

```bash
python -m pytest -q tests
```
```bash
MEDCOMP_SYNTHETIC=1 MEDCOMP_TINY=1 MEDCOMP_ROOT=/tmp/medcomp_dry python scripts/run_all.py --dry_run
```

## Folder structure

```
.
├── README.md  CHANGES.md  RERUN_PLAN.md  methods_benchmark.md
├── requirements.txt               core Python packages (torch/torchvision installed separately, see RERUN_PLAN)
├── requirements-gpu-optional.txt  TensorRT + ONNX, torchao (optional backends)
├── .gitignore                     keeps data, checkpoints and results out of git
├── scripts/                       THE PIPELINE (self-contained: never imports from legacy/)
│   ├── shared/                    shared modules (below)
│   ├── data_pipeline/             build_datasets.py, dataset_stats.py
│   ├── cnn_pipeline/              CNN_train.py, CNN_pruning.py
│   ├── ViT_pipeline/              ViT_imgnet_train.py, ViT_pruning.py
│   ├── quantize.py                precision variants for any model
│   ├── quantization_sweep.py      fp32 → fp16 → bf16 → int8 → int4 per model, non-inferiority
│   ├── bootstrap_eval.py          accuracy + bootstrap CIs + paired tests
│   ├── efficiency_bench.py        size / FLOPs / memory / timing / energy (deduplicated, adaptive)
│   ├── validate_protocol.py       adaptive vs full benchmark protocol + head-size check
│   ├── parity_analysis.py         predictions to energy parity
│   ├── impact_analysis.py         deployment-scale kWh / CO2 / cost / DALY scenarios
│   ├── make_figures.py            radar and parity figures
│   ├── make_paper_tables.py       main results, methods configuration, precision sweep tables
│   └── tools/                     smoke test and OPTIONAL legacy tools
├── legacy/                        the original scripts and notebooks, unchanged (reference only)
├── Archive_files/  Funky/         older experiments, untouched
│
│   created when the pipeline runs (git-ignored; root = the checkout, or $MEDCOMP_ROOT):
├── data_v2/<ds>_224/              {train,val,test}_{images,labels}.npy (memory-mapped) + manifest.json
├── models_v2/<ds>/<model_id>/     meta.json + weights.pt | model.engine (+model.onnx) | model.ts
├── models_v2/<ds>/_trainstate/    optimizer/scheduler state, kept apart from the deployable weights
├── cache_v2/                      uint8 test tensors and calibration sets
└── results_v2/                    every CSV / JSON the scripts write (layout below)
```

`--dry_run` redirects all outputs to `*_dryrun` roots (2 batches per stage, short windows).
`tools/legacy_repro_check.py` and `CNN_pruning.py --legacy_kd` write to `*_repro` roots.
Nothing is ever written inside the legacy data/checkpoint folders (`config.assert_new_output_path`).

**Model ids** are `<source_arch>__<chain>__<precision>__<backend>__s<seed>`, e.g.
`resnet50__pruning_kd0.5+fp16__fp16__torch_eager__s42` or `vit_base__kd-vit_tiny__int8__tensorrt__s42`.
They repeat across datasets, which is why every output is keyed by dataset as well.
Chains: `baseline`, `baseline_ft` (extra-training control), `pruning<r>`, `pruning_kd<r>`, `kd<r>` (CNN),
`kd-<student>` (ViT; the source arch is the teacher), plus `+fp16` and similar for precision variants.

## Shared modules (`scripts/shared/`)

| module | what it holds |
|---|---|
| `config.py` | every path, seed, dataset, hyperparameter and FLAG (single source of truth) |
| `data.py` | memory-mapped dataset loading, cached uint8 test tensor + GPU normalization, PIL loader (training / naive pipeline), calibration set (train split) |
| `metrics.py` | the one metric path: macro OvR AUC (primary), weighted AUC, accuracy, macro F1; multilabel per-label AUC, exact match, Hamming |
| `models.py` | ResNet-50 (prunable widths), timm ViTs (pinned pretrained tag), deployable pruned ViT |
| `artifacts.py` | model folders, meta.json, weights-only saving, model ids, selecting models, references (which baseline a model is compared to) |
| `backends.py` | `load(artifact_dir)` for torch_eager / tensorrt / torch_cpu / torchao_gpu, `build_variant`, evaluation |
| `quantize.py` | builds the precision variants of any fp32 model (used by both pipelines and `quantize.py`) |
| `energy.py` | NVML energy, idle baseline (+ hourly refresh, temperature cooldown), RAPL, CodeCarbon, telemetry, `EnergyWindow`, `CompressionLedger`, adaptive `sliced_energy` |
| `signature.py` | shape signature (layer shapes excluding the head + precision + backend) and representative choice for benchmark deduplication |
| `train.py` | baseline training recipes (AdamW + warmup-cosine + early stopping + best-val selection; `cnn_legacy`) |
| `kd.py` | the unified distillation loss (alpha_distill = 0.5, T = 4, same multilabel loss for CNN and ViT) |
| `bootstrap.py` | per-model subprocess evaluation, bootstrap resampling, paired differences, DeLong |
| `stats.py` | mean/SD/t-CI, median/IQR, CV, Welch t-test, Holm, paired DeLong |
| `results.py` | readers for results_v2/ and the rule matching each model to its same-backend fp32 baseline |
| `plotting.py` | figure style: fonts ≥ 10 pt at final width, colours per method and backend |

## Entry points

Run from the repository root (`python scripts/...`). Every script accepts `--help`.

| script | purpose | example | shared modules |
|---|---|---|---|
| `data_pipeline/build_datasets.py` | download the official MedMNIST 224 files (MD5-checked) and write memory-mappable `.npy` splits | `python scripts/data_pipeline/build_datasets.py --datasets bloodmnist dermamnist pathmnist chestmnist` | config |
| `data_pipeline/dataset_stats.py` | Table 1: split sizes, class counts, imbalance, ChestMNIST label prevalence | `python scripts/data_pipeline/dataset_stats.py` | config, data |
| `tools/gpu_smoke_test.py` | every pipeline in `--dry_run` on real data + real weights; FP16/INT8 conversion; NVML energy and idle checks | `python scripts/tools/gpu_smoke_test.py --build_data` | config, backends, energy (+ runs all scripts) |
| `cnn_pipeline/CNN_train.py` | ResNet-50 baselines | `python scripts/cnn_pipeline/CNN_train.py --datasets bloodmnist` | config, data, models, train, artifacts, backends, energy, metrics |
| `ViT_pipeline/ViT_imgnet_train.py` | ViT-Tiny/Small/Base baselines | `python scripts/ViT_pipeline/ViT_imgnet_train.py --archs tiny small base` | same as above |
| `cnn_pipeline/CNN_pruning.py` | CNN pruning, pruning+KD, KD, extra fine-tune control, and their precision variants | `python scripts/cnn_pipeline/CNN_pruning.py --ratios 0.3 0.5 0.7` | config, data, models, kd, quantize, artifacts, backends, energy, metrics |
| `ViT_pipeline/ViT_pruning.py` | ViT one-shot pruning + recovery, KD pairs, extra fine-tune control, precision variants | `python scripts/ViT_pipeline/ViT_pruning.py --archs tiny small base` | same as above |
| `quantize.py` | (re)build precision variants for chosen models | `python scripts/quantize.py --datasets bloodmnist --variants int8:tensorrt` | quantize, backends, artifacts, energy |
| `bootstrap_eval.py` | accuracy with 95% bootstrap CIs, paired tests vs. references, optional DeLong, mean±SD over seeds | `python scripts/bootstrap_eval.py --delong` | bootstrap, artifacts, backends, metrics, stats |
| `quantization_sweep.py` | precision sweep per model, most aggressive precision within the 1-pp AUC margin | `python scripts/quantization_sweep.py` | bootstrap, quantize, artifacts, backends |
| `efficiency_bench.py` | `--prepare` builds all TRT/INT8/torchao variants + `signatures.csv`; then one uniform, adaptive protocol per unique shape signature (static, timing, energy, profile, CPU, per-dataset overhead), mapped to every (dataset, variant); `--plan` gives counts and GPU-hours | `python scripts/efficiency_bench.py --prepare`, then `--lock_clocks` | backends, energy, signature, data, stats, artifacts, quantize |
| `validate_protocol.py` | head-size check (7 vs 14 classes) and adaptive vs full protocol on ~10 signatures; picks the energy minimum window | `python scripts/validate_protocol.py --lock_clocks` | efficiency_bench, energy, signature, models |
| `parity_analysis.py` | predictions to energy parity with bootstrap CIs, every chain vs. its same-backend fp32 baseline | `python scripts/parity_analysis.py` | results, config |
| `impact_analysis.py` | kWh, CO2, cost and DALY bounds per scenario, per year and over 10 years, gross and net of compression | `python scripts/impact_analysis.py` | results, plotting, config |
| `make_figures.py` | radar charts (higher is better on every axis) and parity plots | `python scripts/make_figures.py` | results, plotting, artifacts |
| `make_paper_tables.py` | main results, methods configuration and precision-sweep tables (CSV + markdown) | `python scripts/make_paper_tables.py` | results, config |
| `tools/verify_medmnist_copies.py` | OPTIONAL: are the legacy blood/derma files exact copies of the official MedMNIST files? | `MEDCOMP_LEGACY_ROOT=/old/root python scripts/tools/verify_medmnist_copies.py` | config, data |
| `tools/legacy_repro_check.py` | OPTIONAL: retrain one CNN baseline with the legacy recipe and compare it with the saved legacy result | `MEDCOMP_LEGACY_ROOT=/old/root python scripts/tools/legacy_repro_check.py --dataset bloodmnist` | config, data, models, train, metrics |
| `tools/export_weights_only.py` | OPTIONAL: strip optimizer state from legacy checkpoints to report their true sizes | `python scripts/tools/export_weights_only.py --report_only` | config, artifacts |

The three OPTIONAL tools are the only code that reads legacy files. They need the old data/checkpoints
(`MEDCOMP_LEGACY_ROOT`) and nothing in the pipeline reads what they write.

## Run order and data flow

```
build_datasets.py ──► data_v2/<ds>_224/*.npy ──┬──► dataset_stats.py ──► results_v2/data/table1_dataset_stats.{csv,md}
                                               │
gpu_smoke_test.py  (checks everything below in --dry_run, writes only *_dryrun)
                                               │
                                               ▼
CNN_train.py ───────────────► models_v2/<ds>/resnet50__baseline__… ───┐   results_v2/baselines/
ViT_imgnet_train.py ────────► models_v2/<ds>/vit_*__baseline__… ──────┤
                                                                      ▼
CNN_pruning.py  (needs the CNN baseline) ─┐      models_v2/<ds>/<pruned | kd | baseline_ft>
ViT_pruning.py  (needs the ViT baselines) ┴──►   + their variants (+fp16/bf16 eager, TRT fp32/fp16/int8, CPU fp32/int8)
                                                 results_v2/{cnn,vit}_compression/  (incl. compression energy)
quantize.py      (optional: add or rebuild variants for any model) ─► models_v2/…  results_v2/quantization/
                                                                      │
                     ┌────────────────────────────────────────────────┼──────────────────────────┐
                     ▼                                                ▼                          ▼
             bootstrap_eval.py                              quantization_sweep.py        efficiency_bench.py --prepare
   results_v2/bootstrap/preds/<ds>/*.npz,            results_v2/quantization/           → signatures.csv
   <ds>_ci.csv, <ds>_paired.csv, <ds>_delong.csv     sweep.csv, sweep_summary.csv     validate_protocol.py
                     │                               (reuses bootstrap preds)           → protocol_validation.json
                     │                                                               efficiency_bench.py
                     │                                                                 results_v2/efficiency/
                     │                                                                 measurements/*.jsonl (per
                     │                                                                 signature) → static_metrics,
                     │                                                                 timing, energy, overhead
                     │                                                                 (per dataset, variant),
                     │                                                                 *_summary, comparisons
                     └──────────────────────────────┬──────────────────────────────────────┘
                                                    ▼
                              parity_analysis.py  (energy.csv + meta.json compression energy)
                                     results_v2/parity/parity.csv
                                                    │
                    ┌───────────────────────────────┼───────────────────────────────┐
                    ▼                               ▼                               ▼
           impact_analysis.py               make_figures.py                make_paper_tables.py
   results_v2/impact/impact.csv      results_v2/figures/radar_*,       results_v2/tables/main_results_*,
   figures/impact_<scenario>_<H>y      parity_*  (also reads           methods_config, precision_sweep
                                       bootstrap + efficiency)          (reads everything above)
```

Every script can be rerun: existing models are reused, never overwritten, so an interrupted run resumes.
`bootstrap_eval.py` and `efficiency_bench.py` read whatever is in `models_v2/`, so run them after all
the models you want to compare exist. Run nothing else on the GPU while `efficiency_bench.py` runs
(it refuses to start if other GPU processes exist unless you pass `--allow_shared`).
