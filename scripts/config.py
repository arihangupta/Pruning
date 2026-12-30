"""All settings. `run.py --test` tries everything on random images with few models, in a separate folder."""
import os
import sys
from pathlib import Path

TEST = "--test" in sys.argv
ROOT = Path(os.environ.get("MEDCOMP_ROOT", "~/medcomp")).expanduser() / ("test" if TEST else "")
DATASETS = {"bloodmnist": 8, "dermamnist": 7, "pathmnist": 9, "chestmnist": 14}  # name: classes
MULTILABEL = "chestmnist"
ARCHS = ["resnet50", "vit_tiny", "vit_small", "vit_base"]
RATIOS = [0.25, 0.5, 0.75]  # fraction of the width that pruning removes
KD = [("vit_base", "vit_small"), ("vit_base", "vit_tiny"), ("vit_small", "vit_tiny")]  # teacher, student
PRECISIONS = ["fp32", "fp16", "int8"]
SEED, BATCH, LR = 42, 64, 1e-4
EPOCHS, FT_EPOCHS, PATIENCE = 50, 10, 10  # baselines and KD | after pruning | early stopping
VIDEO_FPS, BENCH_SECONDS, SINGLES, REPEATS, BOOTSTRAPS = 30, 10, 10, 3, 500  # SINGLES: images with a pause between them
if TEST:
    DATASETS, ARCHS, RATIOS, KD = {"bloodmnist": 8, "chestmnist": 14}, ["resnet50", "vit_tiny"], [0.5], [("resnet50", "vit_tiny")]
    EPOCHS, FT_EPOCHS, BENCH_SECONDS, SINGLES, REPEATS, BOOTSTRAPS = 1, 1, 1, 2, 1, 20
