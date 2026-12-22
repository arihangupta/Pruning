#!/usr/bin/env python3
"""Table 1: per-dataset, per-split sample and class counts (review 8.3).

Multiclass datasets: class counts and Shannon equitability J = H / ln(K) per split.
ChestMNIST (multi-label): per-label prevalence per split, plus the fraction of images with no finding.
All four datasets are the full official MedMNIST+ splits (data_pipeline/build_datasets.py); PathMNIST is
no longer trimmed or balanced, so its counts differ from the legacy table.

Outputs: results_v2/data/table1_dataset_stats.{csv,md}, results_v2/data/class_counts.csv

    python dataset_stats.py [--datasets ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared import config, data  # noqa: E402


def stats(name: str):
    di = data.info(name)
    rows, counts = [], []
    for split in config.SPLITS:
        _, y = data.load_split_arrays(name, split)
        r = {"dataset": name, "split": split, "n": int(len(y)), "num_classes": di.num_classes, "task": di.task}
        if di.multi_label:
            prev = y.mean(axis=0)
            r.update(no_finding_frac=float((y.sum(axis=1) == 0).mean()), mean_labels_per_image=float(y.sum(axis=1).mean()),
                     min_label_prevalence=float(prev.min()), max_label_prevalence=float(prev.max()))
            counts += [{"dataset": name, "split": split, "class": k, "count": int(y[:, k].sum()),
                        "prevalence": float(prev[k])} for k in range(di.num_classes)]
        else:
            c = np.bincount(y, minlength=di.num_classes)
            p = c[c > 0] / c.sum()
            r.update(min_class_count=int(c.min()), max_class_count=int(c.max()),
                     imbalance_ratio=float(c.max() / max(c.min(), 1)),
                     shannon_equitability=float(-(p * np.log(p)).sum() / np.log(di.num_classes)))
            counts += [{"dataset": name, "split": split, "class": k, "count": int(c[k]),
                        "prevalence": float(c[k] / c.sum())} for k in range(di.num_classes)]
        rows.append(r)
    return rows, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=config.DATASETS)
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        config.enable_dry_run()
    rows, counts = [], []
    for n in a.datasets:
        r, c = stats(n)
        rows += r
        counts += c
    out = config.RESULTS_ROOT / "data"
    out.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame(rows)
    t.to_csv(out / "table1_dataset_stats.csv", index=False)
    pd.DataFrame(counts).to_csv(out / "class_counts.csv", index=False)
    (out / "table1_dataset_stats.md").write_text(t.to_markdown(index=False, floatfmt=".3f"))
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
