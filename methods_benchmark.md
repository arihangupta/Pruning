# Efficiency benchmark: methods text (draft to adapt)

Values in [brackets] come from the run: fill them from `results_v2/efficiency/env.json`,
`protocol_validation.json` / `protocol_validation.md` and `head_check.csv`, and from
`python scripts/efficiency_bench.py --plan` after the `--prepare` step.

---

**Efficiency measurement.** Accuracy was always evaluated on the full test set of each dataset. Efficiency
was measured separately on [GPU model, driver, TensorRT version] with [locked / unlocked] SM clocks, and
nothing else ran on the GPU.

*Deduplication.* Inference cost depends on the network's tensor shapes, not on its weights or on the
dataset. We therefore gave each compressed variant a shape signature: a hash of every layer's parameter
shape except the classification head, together with its numeric precision and inference backend. Each
unique signature was benchmarked once. Its measurements were assigned to every (dataset, variant) pair with
the same signature, and each reported value records the dataset on which it was measured. For example, a
ResNet-50 baseline has the same signature in all four datasets, and so does a KD student with its
student-architecture baseline. Pruned ViTs keep a data-dependent number of units per layer, so they
usually have their own signature in each dataset. In total, [N_variants] (dataset, variant) pairs reduced
to [N_signatures] unique signatures. A control experiment checked that the head does not matter: the same
network with a 7-class and a 14-class head differed by at most [x]% in throughput, latency and energy per
image (threshold 1%).

*Protocol.* The same protocol was applied to every signature and every dataset.
- Static metrics: parameters, weight size, FLOPs and peak GPU memory at batch sizes 1 and 32.
- Model-only throughput at batch sizes 1, 8, 32 and 128, with pre-allocated device inputs and no data
  loading, using `torch.utils.benchmark` (`blocked_autorange`, minimum 2 s of timed runs).
- Single-image latency (median and 95th percentile) over at least 300 iterations.
- GPU energy per image at batch sizes 1 and 32.
- GPU configurations: PyTorch eager FP32, FP16, autocast FP16 and BF16; TensorRT FP32, FP16 and INT8;
  for the ViTs, torchao INT8 and INT4 weight-only, compared with the same model at FP32 compiled with the same
  `torch.compile` mode. (torchao INT4 runs all remaining operations in BF16.)
- TensorRT INT8 used explicit quantize/dequantize nodes on every convolution and linear layer. The precision each
  layer really ran in was read from the engine inspector: [x]% of the weights ran in INT8.
- For ResNet-50, INT4 is a simulation (per-channel fake-quantized weights): we report its accuracy only, never
  speed, energy or size.
- CPU configurations: PyTorch FP32 and INT8 at batch sizes 1 and 8, using all [n] physical cores. We
  report latency, throughput and, where the platform exposes RAPL, CPU energy.
- One profiler trace per signature (50 batches at batch size 32) gave the fraction of time the GPU was busy.
- For each dataset's FP32 baselines, end-to-end throughput and host-to-device transfer time on a fixed
  2,048-image test subset.
TensorRT engines and INT8 calibrations (512 training images) were built in a separate step before any
measurement.

*Adaptive stopping.* Each measurement ran until it was stable rather than for a fixed time.
- Warm-up ended when three consecutive 1 s throughput windows agreed within 2% (at most 10 s).
- Energy came from the NVML cumulative energy counter, read at 1 s intervals. After a minimum of
  [10 / 20] s, the window was extended in 5 s steps until the 95% confidence interval half-width of energy
  per image, estimated from the variance between slices, was at most 2% of the mean (at most 30 s). For
  each window we recorded its length and the precision reached.
- GPU idle power was measured for 30 s at the start of each measurement process and again every 60 min.
  Energy per image is reported after subtracting the nearest idle measurement.
- Before each variant, we waited until the GPU had cooled to within 5 °C of its idle temperature (at most 60 s).
- Each signature was measured in 3 independent processes, each benchmarking all signatures in a
  separately seeded random order. Signatures whose throughput or energy varied by more than 3% (coefficient
  of variation) received up to 2 more repeats.
We report the median and the 95% confidence interval across repeats.

*Protocol validation.* Before the main benchmark, we compared this abbreviated protocol with a full
protocol on [10] signatures. The signatures ranged from the smallest to the largest model and covered
ResNet-50 and ViT at FP32, FP16 and INT8. The full protocol used fixed 60 s energy windows, 5 s timing runs
and 5 repeats. Across these signatures, the abbreviated protocol differed from the full one by at most
[max]% (mean absolute difference [mean]%) in throughput, latency and energy per image.
[If re-validation ran: The first comparison exceeded our 3% threshold ([max1]%), so we raised the minimum
energy window to 20 s, which reduced the largest difference to [max2]%.]

**Isolating the effect of compression.** On [PathMNIST] models we separated the network from everything around it. Each
compressed model was measured directly next to the FP32 baseline of the same inference backend, at the same batch
size, in random order and in 3 fresh processes, with inputs already on the GPU (batch sizes 1 to 256). We report the
speedup and the energy ratio (idle power subtracted) with 95% confidence intervals of the paired log ratios. Speedup was
split into the effect of the smaller network, the effect of lower precision, and their interaction. A linear fit
batch time = a + b x batch size gave the fixed overhead and the per-image cost; fits with R2 < 0.98 or a typical error above
15% at any batch size were rejected. We then measured the input pipelines alone (with a no-op model) and end to end, and
called a result model-limited, data-limited or mixed depending on which part the end-to-end rate followed.
[If permitted: core and memory clocks were varied separately to see which one throughput follows.]

**Pruned widths.** Pruning kept the global importance ranking and then rounded each layer: ViT embedding and MLP widths to
multiples of 32, ResNet-50 stage widths to multiples of 8, and whole attention heads with at least one per layer. We report
the target ratio, the achieved unit ratio and the achieved parameter reduction.
