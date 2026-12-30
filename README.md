# Compressing medical-image classifiers

How much accuracy do precision (fp32, fp16, int8), pruning and knowledge distillation cost, and how much speed and energy do
they save? ResNet-50 and ViT-Tiny/Small/Base on BloodMNIST, DermaMNIST, PathMNIST and ChestMNIST (224×224), on an NVIDIA GPU
(at least a T4) with driver 525 or newer.

## Set up (once, on the GPU machine)

```bash
conda create -y -p ~/medcomp/env python=3.11
```
```bash
PYTHONNOUSERSITE=1 NVIDIA_TENSORRT_DISABLE_INTERNAL_PIP=1 ~/medcomp/env/bin/pip install -r requirements.txt
```

## Run

First a short test of every step on random images (its numbers mean nothing):

```bash
~/medcomp/env/bin/python -s scripts/run.py --test
```

Then the real run, inside tmux so that it keeps going after you disconnect:

```bash
tmux new -s medcomp
```
```bash
~/medcomp/env/bin/python -s scripts/run.py 2>&1 | tee -a ~/medcomp/run.log
```

Leave with Ctrl-b, then d. Come back with:

```bash
tmux attach -t medcomp
```

If it stops, or some steps failed, start it again: finished steps are skipped and training continues from its last epoch.
Never start it twice at the same time. To redo a model after changing the code, delete its folder in `~/medcomp/models/<dataset>/`
and its lines in `~/medcomp/bench.csv`.

## Models (per dataset)

| Name | What it is |
|---|---|
| `resnet50`, `vit_*` | fine-tuned from ImageNet weights |
| `*-ft` | the same, trained 10 epochs more (control for the training that follows pruning) |
| `*-prune0.5` | half of the units removed, then 10 epochs. ResNet: activation x gradient x weight, stage by stage with a short retraining after each. ViT: Taylor scores of heads, MLP neurons and embedding dimensions |
| `resnet50-prune0.5-kd` | pruned the same way, then taught by the unpruned model |
| `resnet50-slim0.5-kd` | half as wide from the start, random weights, taught by the full model |
| `vit_tiny-kd-vit_base` | ViT-Tiny from ImageNet weights, taught by ViT-Base |

## Results

`~/medcomp/results.csv` has one row per dataset, model and precision: AUC and accuracy on the full test set, AUC change against
the uncompressed fp32 model (or the fp32 teacher) with 95% bootstrap intervals, size, speed, energy and GPU memory. Everything is
measured on engines that take one image at a time. Times run from the image in main memory to the answer.

| Column | Meaning |
|---|---|
| `single_ms`, `single_max_ms` | one image after a pause of a second, as when a physician opens it: median and slowest |
| `video_ms`, `video_p99_ms` | delay of a frame in a live video of 30 frames per second: median and 99th percentile |
| `video_late`, `video_W` | share of frames not ready before the next one arrives; total GPU power during the video |
| `max_fps`, `J_img` | frames per second and energy per image (above idle) without pauses; `speedup` and `energy_ratio` compare these |
| `gpu_MB_loaded`, `gpu_MB` | GPU memory of the loaded engine, without and with its working memory |
| `break_even_images` | images after which the energy spent on compressing is paid back |

## Files

| File | Content |
|---|---|
| `scripts/config.py` | all settings |
| `scripts/data.py` | download, batches, ViT augmentation |
| `scripts/models.py` | ResNet-50, ViTs, pruning |
| `scripts/train.py` | training and distillation, metrics, energy |
| `scripts/engine.py` | TensorRT engines, int8 |
| `scripts/run.py` | runs everything, writes the results |

`legacy/`, `Archive_files/` and `Funky/` are older experiments that this code does not use.
