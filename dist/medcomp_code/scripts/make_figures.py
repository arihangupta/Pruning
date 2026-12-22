#!/usr/bin/env python3
"""Paper figures (review Section 9.1): radar charts and energy-parity plots. Replaces the plotting cells
of legacy/scripts/visuals_CNN.ipynb and visuals_Vision.ipynb.

Radar (results_v2/figures/radar_<ds>_<family>.{pdf,png}): one panel per (backend, precision), titled with
the batch size, precision and backend. Series are the method chains at config.FIGURES['radar_ratio']
(ResNet-50; for ViT the source arch config.FIGURES['radar_vit_arch'] and its KD students), including INT8 and
every combination available on that backend. Axes, normalized within each panel so that HIGHER IS BETTER:
    macro AUC, throughput                         value / max
    latency, energy per image, peak memory, size  min / value   (legacy used value/max, which inverted these)
Parity (results_v2/figures/parity_<ds>.{pdf,png}): x "Compression energy (kJ)", y "Predictions to energy
parity" (log-log), colour = method, marker = precision, one panel per family x backend, 95% CI bars.
Models with no parity are drawn at the top edge with an open marker.
No embedded tables; fonts >= config.FIGURES['font_size'] pt at the final width.

Inputs: results_v2/bootstrap/<ds>_ci.csv, results_v2/efficiency/{timing_summary,energy_summary,
static_metrics}.csv, results_v2/parity/parity.csv.

    python make_figures.py [--datasets ...] [--dry_run]
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import artifacts, config, plotting, results  # noqa: E402

FIG = config.FIGURES
AXES = [  # (label, column, higher_is_better)
    ("AUC", "auc", True),
    ("Throughput", "throughput", True),
    ("Latency", "latency", False),          # bs = 1 (stated in the figure title)
    ("Energy", "energy", False),            # per image
    ("Memory", "memory", False),            # peak allocated
    ("Size", "size", False),                # weight bytes
]


def radar_table(ds: str) -> pd.DataFrame:
    metas = results.metas(ds)
    auc = results.bootstrap_metric(ds, "auc_macro")
    ts = results.read_csv(results.eff_dir() / "timing_summary.csv")
    es = results.read_csv(results.eff_dir() / "energy_summary.csv")
    st = results.read_csv(results.eff_dir() / "static_metrics.csv")
    for df in (ts, es):
        if not df.empty:
            df.drop(df[(df["dataset"] != ds) | (df.get("compiled", pd.Series("", index=df.index)).fillna("") != "")].index, inplace=True)
    if not st.empty:
        st = st[st["dataset"] == ds]
    rows = []
    for mid, m in metas.items():
        if m["backend"] in config.ACCURACY_ONLY_BACKENDS:
            continue
        cpu = m["backend"] == "torch_cpu"
        bs = FIG["radar_batch_size_cpu"] if cpu else FIG["radar_batch_size_gpu"]

        def pick(df, col, b):
            if df.empty or col not in df:
                return np.nan
            g = df[(df["model_id"] == mid) & (df["batch_size"] == b)]
            if cpu and not g.empty and "threads" in g:
                g = g[g["threads"] == g["threads"].max()]
            return float(g[col].iloc[0]) if not g.empty else np.nan

        s = st[st["model_id"] == mid] if not st.empty else st
        a = auc[auc["model_id"] == mid] if not auc.empty else auc
        mem_col = f"device_memory_MB_bs{FIG['radar_batch_size_gpu']}"
        rows.append({"model_id": mid, "source_arch": m["source_arch"], "family": results.family(m),
                     "method": results.method_of(m), "method_chain": m["method_chain"],
                     "base_chain": artifacts.base_chain(m["method_chain"]), "precision": m["precision"],
                     "backend": m["backend"], "seed": m["seed"], "batch_size": bs,
                     "auc": float(a["point"].iloc[0]) if not a.empty else np.nan,
                     "throughput": pick(ts, "throughput_img_s_median", bs),
                     "latency": pick(ts, "latency_ms_p50_median", 1),
                     "energy": pick(es, "energy_per_image_J_mean", bs),
                     "memory": float(s[mem_col].iloc[0]) if not s.empty and mem_col in s else np.nan,
                     "size": float(m.get("weight_bytes", np.nan))})
    return pd.DataFrame(rows)


def in_radar(r) -> bool:
    """ResNet-50 (or the configured ViT and its KD students), the configured seed, chains without a ratio
    (baseline, baseline_ft, ViT kd-<student>) or at the configured prune ratio."""
    arch = "resnet50" if r["family"] == "cnn" else FIG["radar_vit_arch"]
    if r["source_arch"] != arch or r["seed"] != FIG["seed"]:
        return False
    m = re.search(r"\d+\.\d+", r["base_chain"])
    return m is None or float(m.group()) == float(FIG["radar_ratio"])


def normalize(g: pd.DataFrame) -> pd.DataFrame:
    g = g.copy()
    for _, col, higher in AXES:
        v = g[col].astype(float)
        if v.notna().sum() == 0:
            g[col + "_n"] = np.nan
        elif higher:
            g[col + "_n"] = v / v.max()
        else:
            g[col + "_n"] = v.min() / v
    return g


def radar(ds: str, tab: pd.DataFrame):
    paths = []
    tab = tab[tab.apply(in_radar, axis=1)] if not tab.empty else tab
    for fam in ("cnn", "vit"):
        t = tab[tab["family"] == fam]
        panels = [(b, p) for b in ("tensorrt", "torch_eager", "torchao_gpu", "torch_cpu")
                  for p in config.PRECISIONS if ((t["backend"] == b) & (t["precision"] == p)).any()]
        if not panels:
            continue
        plotting.setup()
        ncol = min(2, len(panels))
        nrow = int(np.ceil(len(panels) / ncol))
        w = FIG["width_in"]
        fig, axs = plotting.plt.subplots(nrow, ncol, figsize=(w, 3.3 * nrow + 1.3),
                                         subplot_kw={"projection": "polar"}, squeeze=False)
        chains = sorted(t["base_chain"].unique(), key=lambda c: (list(plotting.METHOD_COLORS).index(
            results.method_of({"method_chain": c})) if results.method_of({"method_chain": c}) in plotting.METHOD_COLORS else 9, c))
        styles = {}
        for c in chains:
            meth = results.method_of({"method_chain": c})
            n = sum(1 for k in styles if results.method_of({"method_chain": k}) == meth)
            styles[c] = (plotting.METHOD_COLORS.get(meth, "#777"), ["-", "--", ":", "-."][n % 4])
        for ax, (be, prec) in zip(axs.flat, panels):
            g = normalize(t[(t["backend"] == be) & (t["precision"] == prec)])
            axes = [(lab, col) for lab, col, _ in AXES if g[col + "_n"].notna().any()]
            ang = np.linspace(0, 2 * np.pi, len(axes), endpoint=False).tolist()
            for _, r in g.iterrows():
                vals = [r[col + "_n"] if np.isfinite(r[col + "_n"]) else 0.0 for _, col in axes]
                col, ls = styles[r["base_chain"]]
                ax.plot(ang + ang[:1], vals + vals[:1], color=col, ls=ls, lw=1.6)
                ax.fill(ang + ang[:1], vals + vals[:1], color=col, alpha=0.06)
            ax.set_xticks(ang)
            ax.set_xticklabels([lab for lab, _ in axes])
            ax.set_ylim(0, 1.05)
            ax.set_yticks([0.5, 1.0])
            ax.set_yticklabels(["0.5", "1"], color="#777777")
            ax.set_rlabel_position(np.degrees(np.pi / len(axes)))      # between the first two axes
            ax.tick_params(axis="x", pad=6)
            bs = int(g["batch_size"].iloc[0])
            ax.set_title(f"{be}, {prec}, bs={bs}", pad=14)
        for ax in list(axs.flat)[len(panels):]:
            ax.set_visible(False)
        handles = [plotting.plt.Line2D([0], [0], color=styles[c][0], ls=styles[c][1], lw=1.6) for c in chains]
        fig.legend(handles, chains, loc="lower center", ncol=min(4, len(chains)), frameon=False)
        arch = "ResNet-50" if fam == "cnn" else FIG["radar_vit_arch"]
        fig.suptitle(f"{ds}: {arch}, prune ratio {FIG['radar_ratio']}. Normalized within each panel, higher is better\n"
                     f"(latency at bs=1; throughput, energy per image and peak memory at the panel's bs)")
        fig.tight_layout(rect=(0, 0.04 + 0.03 * (len(chains) > 4), 1, 1))
        paths += plotting.save(fig, f"radar_{ds}_{fam}")
    return paths


def parity_fig(ds: str):
    par = results.read_csv(config.RESULTS_ROOT / "parity" / "parity.csv")
    if par.empty or "predictions_to_energy_parity" not in par:
        return []
    par = par[(par["dataset"] == ds) & par["compression_energy_J"].notna() & par["e_img_J"].notna()]
    if par.empty:
        return []
    groups = [(f, b) for f in ("cnn", "vit") for b in ("tensorrt", "torch_eager", "torchao_gpu", "torch_cpu")
              if ((par["family"] == f) & (par["backend"] == b)).any()]
    plotting.setup()
    ncol = min(2, len(groups))
    nrow = int(np.ceil(len(groups) / ncol))
    w = FIG["width_in"]
    fig, axs = plotting.plt.subplots(nrow, ncol, figsize=(w, 2.9 * nrow + 0.8), squeeze=False)
    finite = par["predictions_to_energy_parity"].replace(np.inf, np.nan)
    top = float(np.nanmax(finite)) * 10 if finite.notna().any() else 1e6
    for ax, (fam, be) in zip(axs.flat, groups):
        g = par[(par["family"] == fam) & (par["backend"] == be)]
        for _, r in g.iterrows():
            x = max(r["compression_energy_J"], 1e-3) / 1e3
            col = plotting.METHOD_COLORS.get(r["method"], "#777")
            mk = plotting.PRECISION_MARKERS.get(r["precision"], "o")
            p = r["predictions_to_energy_parity"]
            if np.isfinite(p) and p > 0:
                lo, hi = r.get("parity_ci_low", np.nan), r.get("parity_ci_high", np.nan)
                hi = top if not np.isfinite(hi) else hi
                yerr = [[max(p - lo, 0) if np.isfinite(lo) else 0], [max(hi - p, 0)]]
                ax.errorbar(x, p, yerr=yerr, fmt=mk, color=col, ms=6, lw=0.9, capsize=2)
            else:
                ax.plot(x, top, mk, mfc="none", mec=col, ms=7, mew=1.3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.axhline(top, color="#BBBBBB", lw=0.8, ls=":")
        ax.set_ylim(top=top * 6)
        ax.text(0.01, top * 1.3, "no parity", transform=ax.get_yaxis_transform(), ha="left", va="bottom",
                color="#777777")
        ax.set_xlabel("Compression energy (kJ)")
        ax.set_ylabel("Predictions to energy parity")
        bs = int(g["batch_size"].iloc[0])
        ax.set_title(f"{'ResNet-50' if fam == 'cnn' else 'ViT'}: {be}, bs={bs}")
    for ax in list(axs.flat)[len(groups):]:
        ax.set_visible(False)
    meths = [m for m in plotting.METHOD_COLORS if (par["method"] == m).any()]
    precs = [p for p in plotting.PRECISION_MARKERS if (par["precision"] == p).any()]
    h = [plotting.plt.Rectangle((0, 0), 1, 1, color=plotting.METHOD_COLORS[m]) for m in meths] + \
        [plotting.plt.Line2D([0], [0], marker=plotting.PRECISION_MARKERS[p], ls="", color="#444") for p in precs]
    fig.legend(h, [plotting.METHOD_LABELS[m] for m in meths] + precs, loc="lower center",
               ncol=min(5, len(h)), frameon=False)
    fig.suptitle(f"{ds}: predictions to energy parity (idle-subtracted energy, same-backend fp32 baseline)")
    fig.tight_layout(rect=(0, 0.06 + 0.04 * (len(h) > 5), 1, 1))
    return plotting.save(fig, f"parity_{ds}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=config.DATASETS)
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        config.enable_dry_run()
    made = []
    for ds in a.datasets:
        tab = radar_table(ds)
        if tab.empty:
            continue
        made += radar(ds, tab)
        made += parity_fig(ds)
    print(f"[figures] {len(made)} files -> {plotting.out_dir()}")
    for p in made:
        print("  ", p)


if __name__ == "__main__":
    main()
