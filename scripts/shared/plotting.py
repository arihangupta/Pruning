"""Common figure style for make_figures.py and impact_analysis.py: fonts >= config.FIGURES['font_size']
at the final printed width (figures are created at their final size, never scaled down), no embedded
tables, consistent colours per method and per backend."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import config  # noqa: E402

METHOD_COLORS = {"baseline": "#4D4D4D", "baseline_ft": "#9E9E9E", "pruning": "#1F77B4",
                 "pruning_kd": "#2CA02C", "kd": "#D62728"}
BACKEND_COLORS = {"tensorrt": "#1F77B4", "torch_eager": "#FF7F0E", "torch_cpu": "#2CA02C", "torchao_gpu": "#9467BD"}
PRECISION_MARKERS = {"fp32": "o", "fp16": "s", "amp_fp16": "s", "bf16": "D", "int8": "^", "int4": "v"}
METHOD_LABELS = {"baseline": "Precision only", "baseline_ft": "Extra fine-tune (control)", "pruning": "Pruning",
                 "pruning_kd": "Pruning + KD", "kd": "KD"}


def setup():
    fs = config.FIGURES["font_size"]
    plt.rcParams.update({"font.size": fs, "axes.titlesize": fs, "axes.labelsize": fs, "xtick.labelsize": fs,
                         "ytick.labelsize": fs, "legend.fontsize": fs, "figure.titlesize": fs + 1,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})


def out_dir() -> Path:
    d = config.RESULTS_ROOT / "figures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save(fig, name: str):
    paths = []
    for fmt in config.FIGURES["formats"]:
        p = out_dir() / f"{name}.{fmt}"
        fig.savefig(p, dpi=config.FIGURES["dpi"], bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def model_label(row, with_arch=False) -> str:
    chain = str(row["method_chain"])
    lab = chain if f"+{row['precision']}" in chain else f"{chain} [{row['precision']}]"
    return f"{row['source_arch']} {lab}" if with_arch else lab
