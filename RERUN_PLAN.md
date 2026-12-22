# RERUN PLAN

> **How to run it now:** `scripts/run_all.py` runs every step below in order, unattended and resumable.
> Commands to copy: [AWS_RUN.md](AWS_RUN.md). The per-step commands in sections 3-4 still work by hand.
>
> **Rough GPU-instance hours, one seed, one A10G with 8 vCPUs.** These are planning ranges from image counts, epoch limits (baselines and
> KD, ResNet and ViT, stop early between 15 and 50 epochs) and assumed throughputs. Nothing has been measured on a GPU yet; `run_all.py --status` replaces
> them with estimates from real job times.
>
> | stages | hours |
> |---|---|
> | 1-3 checks, download, caches | 1-3 |
> | 4-5 baselines (4 ResNet-50 + 12 ViT) | 11-40 |
> | 6-7 compression (40 CNN + 60 ViT models) | 40-130 |
> | 8 engines, quantization, full-test-set evaluation of every variant (CPU variants dominate) | 12-40 |
> | 9 protocol validation | 3-9 |
> | 10 efficiency benchmark (504 unique signatures predicted) | 18-94, typical 34 |
> | 11 isolation experiment (one dataset, 3 repeats) | 8-25 |
> | 12-16 analysis | 1-6 |
> | **total** | **about 90-350, most likely 145-215** |
>
> Seeds 42 43 44 repeat stages 4-8 and 12 three times. Stage 10 grows only by the newly shaped pruned ViTs.

Everything is retrained and re-measured with the new pipeline on one AWS GPU instance. Legacy results stay
where they are and are never overwritten; nothing in the new pipeline reads them.

## 1. Which legacy results are invalidated

| legacy result | why it cannot be used |
|---|---|
| **All CNN pruning / KD accuracy** (`regional_pruning`, `hybrid_pruning`, `slim_kd`, `_fp16` variants) | layer4-only freezing bug: after calibration only layer4 was trained (CHANGES, Findings 1) |
| **All KD and pruning_kd models, CNN and ViT** | must be retrained under the unified KD settings (alpha_distill 0.5, T 4, same multilabel loss for both) |
| All ViT one-shot pruning models | threshold removed k+1 units plus ties; LayerNorm eps 1e-5 vs timm 1e-6 |
| Everything on PathMNIST | trimmed, class-balanced subset → now the full official splits |
| Blood/Derma results | the data source changes from `datasets_balanced/` to the official files. If `verify_medmnist_copies.py` reports IDENTICAL, the old data was the same, but the models are retrained anyway (new recipe) |
| CNN baselines | the training recipe changes to the parity recipe (AdamW + cosine + best-val), so they are not comparable with the new ViT baselines |
| All timing, throughput, latency and energy per image | warmup inside the energy tracker, dataloader inside the timed region, worker respawning (2.3) |
| All compression energy | windows contained evaluation, profiling, saving, downloads, `sleep(2)`, nested runs (2.4) |
| ViT model sizes | optimizer and scheduler state inside the `.pth` (2.1) |
| All AUCs from benchmarking / bootstrap scripts | weighted instead of macro AUC (2.2); "amp" or fp32 rebuilds instead of the real INT8/FP16 model |
| ViT analysis tables | pooled tiny/small/base models (2.7); KD sparsity labels wrong (2.6) |
| Median-bootstrap / Wilcoxon statistics | replaced by Welch + Holm and paired bootstrap (4.3) |
| DALY / break-even figures | built on the invalid energy and accuracy numbers above (replaced in Sections 6–7) |

Net effect: no legacy number is reused. Legacy checkpoints remain useful only for the optional
reproduction check and for `export_weights_only.py` size reports.

## 2. Hardware and instance notes

* **GPU:** use one Ampere-or-newer NVIDIA GPU, e.g. `g5.*` (A10G 24 GB), `g6.*` (L4 24 GB) or `p4d` (A100).
  - BF16 needs Ampere or newer. On `g4dn` (T4) or `p3` (V100) the bf16 variants are not meaningful.
  - The estimates below assume one A10G (g5.2xlarge: 8 vCPU, 32 GB RAM). An A100 is roughly 2.5–3× faster for training.
* **TensorRT INT8 (and FP16) engines are specific to the GPU architecture and the TensorRT version. They must
  be built on the benchmarking machine.** The pipeline builds them where it runs. Never copy `models_v2/`
  engines from another instance type. If you change instance type, rebuild the variants with `quantize.py`.
* **Use the same instance for every efficiency run,** and run all of `efficiency_bench.py` in one
  session if possible. Timing and energy are only comparable within one GPU type, driver and clock state.
* **Clocks:** `--lock_clocks` uses `sudo -n nvidia-smi -pm 1 / -lgc`. The default `ubuntu` user on AWS has
  passwordless sudo, so this works. The lock status is written to env.json and to every row.
* **CPU energy:** AWS VMs normally do not expose Intel RAPL (`/sys/class/powercap`).
  - The CPU energy columns will then be NaN, and the method column says why. `efficiency_bench.py` then
    skips the CPU energy windows (`energy_stop_reason = rapl_unavailable`) and still measures CPU latency
    and throughput.
  - CodeCarbon falls back to its TDP estimate for the CPU, and its logged tracking mode records this.
  - GPU energy (NVML) is unaffected.
  - If CPU energy matters for the paper, use a bare-metal instance (`*.metal`) for the Section 5.5 runs.
* **CodeCarbon grid intensity:** set `ENERGY["codecarbon_country_iso"]` / `codecarbon_region` in `config.py`
  to the instance's AWS region (e.g. `"USA"` / `"virginia"` for us-east-1). This uses a fixed grid and avoids
  a geolocation call on every window.
* **Disk:** ~40 GB of data (the uncompressed, memory-mappable `.npy` files; PathMNIST is the largest) plus
  ~100–150 GB of models and variants. Use a ≥ 300 GB gp3 EBS volume, and set `MEDCOMP_ROOT` to it if the
  root disk is smaller.
* **RAM:** datasets are memory-mapped, so 32 GB is enough. Bootstrap evaluation runs one model per
  subprocess and retries with fewer resamples if a process is killed.
* **Run long jobs inside `tmux`** (or `nohup`) so an SSH disconnect does not kill them. Every script
  resumes where it stopped.

## 3. Setting up the AWS instance

Code travels through git. Data is built on the instance, and models and results are produced there.
`.gitignore` keeps data, checkpoints and results out of git.

On your laptop:

```bash
git add -A && git commit -m "Refactored pipeline" && git push origin main
```

On the instance (an AWS Deep Learning AMI with PyTorch already has the NVIDIA driver, CUDA, torch and torchvision):

```bash
git clone https://github.com/arihangupta/Pruning.git && cd Pruning
```

```bash
nvidia-smi && python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
```

```bash
pip install -r requirements.txt
```

```bash
pip install -r requirements-gpu-optional.txt
```

If torch is not preinstalled, install the CUDA build matching the driver first, e.g.
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`. TensorRT's wheel must
match torch's CUDA major version. torchao must match the torch version; skip it if pip cannot resolve it
(it is optional and off by default).

Optional: if the root disk is small, put all outputs on a larger volume:

```bash
export MEDCOMP_ROOT=/data/pruning
```

To get code changes later: commit and push on the laptop, then `git pull` on the instance. Results come back
to the laptop with `scp` / `rsync` or an S3 bucket (not git; they are git-ignored). The CSV/JSON files under
`results_v2/` are small. `models_v2/` is large and usually only needs to stay on the instance.

## 4. Rerun order

Each step lists its outputs and an estimated time on one A10G for one seed (`TRAIN_SEEDS = [42]`). These are
rough estimates (±50%) from model sizes and epoch budgets. With 3 seeds, steps 3–6 take 3× as long.

| # | command | produces | est. time |
|---|---|---|---|
| 0 | `python scripts/data_pipeline/build_datasets.py` | `data_v2/<ds>_224/` + manifest | 0.5 h (download, CPU) |
| 1 | `python scripts/tools/gpu_smoke_test.py` | `results_v2_dryrun/smoke/` (pass/fail per check, pip freeze) | 0.5 h |
| 2 | `python scripts/data_pipeline/dataset_stats.py` | Table 1 | minutes |
| 3a | `python scripts/cnn_pipeline/CNN_train.py` | 4 ResNet-50 baselines | ~5 h |
| 3b | `python scripts/ViT_pipeline/ViT_imgnet_train.py` | 12 ViT baselines (3 archs × 4 datasets) | ~11 h |
| 4 | `python scripts/cnn_pipeline/CNN_pruning.py` | pruning / pruning_kd / kd × 3 ratios, baseline_ft, all variants | ~22-75 h |
| 5 | `python scripts/ViT_pipeline/ViT_pruning.py` | pruning × 3 ratios × 3 archs, baseline_ft × 3, KD × 3 pairs, all variants | ~33 h |
| 6 | `python scripts/bootstrap_eval.py --delong` | CIs, paired tests | ~6 h (CPU-INT8 evaluation of ViT-B dominates) |
| 7 | `python scripts/quantization_sweep.py` | sweep tables (reuses step 6 predictions) | ~1 h |
| 8a | `python scripts/efficiency_bench.py --prepare` | every TensorRT engine, INT8 calibration and torchao variant (reused if already built); `results_v2/efficiency/signatures.csv` | ~2–4 h (engine builds; mostly done in steps 4–5 already) |
| 8b | `python scripts/efficiency_bench.py --plan` | exact variant / signature counts and GPU-hour estimate from the real shapes | seconds |
| 8c | `python scripts/validate_protocol.py --lock_clocks` | head-size check, adaptive vs full protocol on ~10 signatures, `protocol_validation.{json,csv,md}` | **~3.7 h** (3.0–6.5), +0.9 h if re-validation is needed |
| 8d | `python scripts/efficiency_bench.py --lock_clocks` | `results_v2/efficiency/` (uses the window chosen in 8c) | **~32 h** (17–88) |
| 9 | `python scripts/parity_analysis.py` | `results_v2/parity/parity.csv` | minutes (CPU) |
| 10 | `python scripts/impact_analysis.py` | `results_v2/impact/impact.csv`, impact figure | minutes (CPU) |
| 11 | `python scripts/make_figures.py` | `results_v2/figures/` (radar, parity) | minutes (CPU) |
| 12 | `python scripts/make_paper_tables.py` | `results_v2/tables/` (main results, methods configuration, precision sweep) | minutes (CPU) |

* Steps 3a and 3b can run back to back in one `tmux` session (`&&`). Steps 4 and 5 need their baselines.
* Training time grows mostly with PathMNIST: the full set is ~6× larger than the trimmed subset, and it and
  ChestMNIST account for ~90% of the training images.
* Step 8 must run with nothing else on the GPU, after steps 4–5 have produced every model you want to compare.
  Run 8a → 8c → 8d in this order, on the same instance, in one session.
* Steps 9–12 need no GPU and only read `results_v2/` and `models_v2/*/meta.json`. They can run on the instance
  or on your laptop after copying those folders back (meta.json files only; weights are not needed).

### Efficiency benchmark (step 8)

The benchmark uses one uniform protocol on all four datasets (no tiers, no dataset subsets). It is described
in `methods_benchmark.md` and implemented in `efficiency_bench.py`. Accuracy is not part of it: step 6 always
evaluates on the full test sets.

**Counts.** Computed with `efficiency_bench.py --plan --plan_from_config` from the configured variant list
(1 seed, 3 pruning ratios, 3 ViT sizes, 3 ViT KD pairs, `VARIANTS` + torchao, `amp_fp16` as a runtime mode
of every fp32 torch_eager model). Signatures are predicted from the architecture rules in
`efficiency_bench.planned_table`. Re-run `--plan` after step 8a to get the counts from the real shapes. The
one uncertain rule is ViT pruning, whose per-layer widths depend on the data and are assumed to differ in
every dataset.

| | count |
|---|---|
| fp32 source models | 116 (29 per dataset) |
| (dataset, variant) rows reported | see `efficiency_bench.py --plan_from_config --plan` (now 1,260 rows, 504 signatures: 418 GPU + 86 CPU) |
| unique shape signatures measured | **473**: 387 GPU (43 bodies × 9 GPU precision/backend pairs) + 86 CPU (43 × 2) |
| of which need torchao | 86 (if torchao is not installed they are skipped: 387 → 301 GPU signatures) |
| per-dataset overhead runs (fp32 baselines) | 16 (4 architectures × 4 datasets) |

The 43 bodies are:
- ResNet-50 full, shared by baseline and baseline_ft in all four datasets;
- one ResNet-50 body per pruning ratio (3), each shared by pruning, pruning_kd and kd in all four datasets;
- the three ViT architectures (3), shared by baseline, baseline_ft and the KD students of that size;
- 36 pruned ViTs (3 archs × 3 ratios × 4 datasets).

**GPU-hours** (one A10G-class GPU; typical, with the low–high range in brackets). From
`efficiency_bench.estimate_hours`; the per-unit seconds are in `TIME_MODEL` there:

| run | GPU-hours |
|---|---|
| validation (`validate_protocol.py`): head check + ~10 signatures × (adaptive 3 repeats + full 5 repeats with 60 s windows) | **3.7** (3.0–6.5) |
| re-validation with a 20 s minimum energy window, only if a metric differs by > 3% | 0.9 (0.6–2.0) |
| main benchmark: 473 signatures × 3 repeats (+2 for the ~20% with CV > 3%), static + profile once | **31.9** (16.7–88.1) |
| main benchmark without torchao (301 GPU signatures) | 25.9 (13.6–71.2) |

The high end assumes every energy window hits the 30 s cap and every cooldown hits 60 s. For comparison, the
previous protocol (60 s windows at 6 batch sizes, 5 repeats, no deduplication) was estimated at ≈ 560 GPU-hours.

**Run order.** `--prepare` (8a) → `validate_protocol.py` (8c) → main benchmark (8d). The main benchmark reads
the energy minimum window chosen by validation from `results_v2/efficiency/protocol_validation.json` and records
it in env.json and in every energy row. Every measurement row is written as soon as it is taken
(`measurements/*.jsonl`). If the run is interrupted, start the same command again: completed
(signature, kind, batch size, repeat) units are skipped.

### Optional checks (need the legacy files: copy them to the instance or run on the old server)

`legacy_repro_check.py` and `verify_medmnist_copies.py` read files that exist only on the old server
(`datasets_balanced/`, `PruneAndTrain/…`). Either run them there after a `git pull`, or copy those folders
to the instance (`rsync`/S3, never git). Then point the tools at the copy:

```bash
export MEDCOMP_LEGACY_ROOT=/path/to/old/Pruning/root
```

```bash
python scripts/tools/verify_medmnist_copies.py --datasets bloodmnist dermamnist
```

```bash
python scripts/tools/legacy_repro_check.py --dataset bloodmnist
```

* `verify_medmnist_copies.py` needs the official arrays too, so run step 0 first. It writes
  `results_v2/data/medmnist_copy_check.json` with IDENTICAL or DIFFERENT per dataset. **The blood/derma
  verification has not been run yet:** the legacy files are not on the development machine.
* `legacy_repro_check.py` retrains one ResNet-50 baseline with `cnn_legacy` (~0.5 h for BloodMNIST) into
  `models_v2_repro/` and compares it with the saved legacy result: |ΔAUC| ≤ 0.01 and |Δacc| ≤ 0.02 pass.
  `--skip_retrain` only re-evaluates the legacy checkpoint.
* Legacy KD reproduction (optional): after `legacy_repro_check.py`, run
  `python scripts/cnn_pipeline/CNN_pruning.py --datasets bloodmnist --methods kd --ratios 0.5 --legacy_kd`.
  It uses the repro baseline and writes to `*_repro`.
