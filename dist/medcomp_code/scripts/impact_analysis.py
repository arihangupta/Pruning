#!/usr/bin/env python3
"""Deployment-scale impact (review Section 7; replaces legacy/scripts/DALY_vis.ipynb).

Reads measured energy only: per-image energy of each model and of its matched baseline, plus compression
energy, from results_v2/parity/parity.csv (run parity_analysis.py first). Nothing is hard-coded except the
explicit scenario parameters in config.IMPACT.

Fixes vs the notebook:
  * its 'AMC' scenario multiplied the single-center volumes by 220 centers but was described as one center:
    both 'single_center' and 'multi_center_220' are reported, clearly labelled;
  * its national scenario applied 100k predictions x 10 models to BOTH radiology and pathology, silently
    doubling the volume: each modality's volume is an explicit parameter, and results are reported per
    modality and combined;
  * the time horizon is explicit (per year and over 10 years: config.IMPACT['horizons_years']).

For each scenario x modality (radiology, pathology, combined) x model x horizon, rows for four bases:
  model           energy the compressed model uses
  reference       energy the matched baseline (fp32, same backend) uses
  gross_saving    reference - model
  net_saving      gross_saving - compression energy (paid once per scenario by default; FLAG
                  compression_once_per_scenario=False charges it once per center)
with kWh, kg CO2 (configured grid intensity, default U.S. average; and the CodeCarbon intensity recorded
in env.json), electricity cost, and DALYs with damage factors 2.0e-7 and 6.2e-7 DALY/kg CO2. These two
factors are SOCIOECONOMIC SCENARIO BOUNDS, not an uncertainty interval.

Modality -> dataset whose measured energy is used: config.IMPACT['modality_dataset']
(radiology: ChestMNIST, pathology: PathMNIST). 'combined' needs the same model id on both datasets.

Outputs: results_v2/impact/impact.csv and results_v2/figures/impact_<scenario>_<H>y.{pdf,png}
(one clean figure, no embedded tables).

    python impact_analysis.py [--dry_run]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import config, plotting, results  # noqa: E402

J_PER_KWH = 3.6e6
IMP = config.IMPACT


def quantities(kwh: float, cc_intensity: float) -> dict:
    kg = kwh * IMP["grid_intensity_g_per_kWh"] / 1000.0
    kg_cc = kwh * cc_intensity / 1000.0 if np.isfinite(cc_intensity) else np.nan
    return {"kWh": kwh, "kg_CO2": kg, "kg_CO2_codecarbon": kg_cc, "cost_usd": kwh * IMP["price_usd_per_kWh"],
            "daly_low_bound": kg * IMP["daly_per_kg_co2"]["low"], "daly_high_bound": kg * IMP["daly_per_kg_co2"]["high"],
            "daly_low_bound_codecarbon": kg_cc * IMP["daly_per_kg_co2"]["low"],
            "daly_high_bound_codecarbon": kg_cc * IMP["daly_per_kg_co2"]["high"]}


def build(par: pd.DataFrame, cc_intensity: float) -> pd.DataFrame:
    par = par[par["e_img_J"].notna() & par["e_img_ref_J"].notna()] if "e_img_J" in par else par.iloc[0:0]
    rows = []
    for sc in IMP["scenarios"]:
        for H in IMP["horizons_years"]:
            per_mod = {}
            for mod, ds in IMP["modality_dataset"].items():
                n_img = sc["centers"] * sc["images_per_center_per_year"][mod] * sc["models_per_image"] * H
                comp_mult = 1 if IMP["compression_once_per_scenario"] else sc["centers"]
                for _, r in par[par["dataset"] == ds].iterrows():
                    e = {"model": n_img * r["e_img_J"], "reference": n_img * r["e_img_ref_J"],
                         "compression": comp_mult * (r["compression_energy_J"] if np.isfinite(r["compression_energy_J"]) else np.nan)}
                    per_mod.setdefault(r["model_id"], {})[mod] = (r, n_img, e)
            for mid, mods in per_mod.items():
                groups = [(m, [m]) for m in mods] + ([("combined", list(mods))] if len(mods) == len(IMP["modality_dataset"]) else [])
                for mod_name, members in groups:
                    r0 = mods[members[0]][0]
                    tot = {k: sum(mods[m][2][k] for m in members) for k in ("model", "reference", "compression")}
                    n_img = sum(mods[m][1] for m in members)
                    bases = {"model": tot["model"], "reference": tot["reference"],
                             "gross_saving": tot["reference"] - tot["model"],
                             "net_saving": tot["reference"] - tot["model"] - tot["compression"]}
                    for basis, joules in bases.items():
                        rows.append({"scenario": sc["name"], "scenario_label": sc["label"], "modality": mod_name,
                                     "datasets": "+".join(IMP["modality_dataset"][m] for m in members),
                                     "horizon_years": H, "predictions": n_img, "model_id": mid,
                                     "family": r0["family"], "source_arch": r0["source_arch"], "method": r0["method"],
                                     "method_chain": r0["method_chain"], "precision": r0["precision"],
                                     "backend": r0["backend"], "reference_model": r0["reference_model"],
                                     "basis": basis, "compression_energy_J": tot["compression"],
                                     "batch_size": r0["batch_size"], **quantities(joules / J_PER_KWH, cc_intensity)})
    df = pd.DataFrame(rows)
    if not df.empty:
        df["grid_intensity_g_per_kWh"] = IMP["grid_intensity_g_per_kWh"]
        df["codecarbon_intensity_g_per_kWh"] = cc_intensity
        df["price_usd_per_kWh"] = IMP["price_usd_per_kWh"]
        df["daly_factors_note"] = "socioeconomic scenario bounds, not uncertainty"
    return df


def figure(df: pd.DataFrame):
    sc, H = IMP["figure_scenario"], IMP["figure_horizon_years"]
    d = df[(df["scenario"] == sc) & (df["horizon_years"] == H) & (df["basis"] == "net_saving")]
    if d.empty:
        return []
    mod = "combined" if (d["modality"] == "combined").any() else d["modality"].iloc[0]
    d = d[d["modality"] == mod]
    for be in ("tensorrt", "torch_eager", "torch_cpu"):       # one backend per figure: no cross-backend bars
        if (d["backend"] == be).any():
            d = d[d["backend"] == be]
            break
    ratio = config.FIGURES["radar_ratio"]
    keep = d["method_chain"].str.contains(str(ratio), regex=False) | ~d["method_chain"].str.contains(r"\d\.\d")
    d = d[keep & (d["source_arch"].isin(["resnet50", config.FIGURES["radar_vit_arch"]]))]
    fams = [f for f in ("cnn", "vit") if (d["family"] == f).any()]
    if not fams:
        return []
    plotting.setup()
    heights = [max(2.0, 0.32 * (d["family"] == f).sum() + 1.0) for f in fams]
    fig, axes = plotting.plt.subplots(len(fams), 1, figsize=(config.FIGURES["width_in"], sum(heights)),
                                      gridspec_kw={"height_ratios": heights}, squeeze=False)
    sc_label = next(s["label"] for s in IMP["scenarios"] if s["name"] == sc)
    for ax, fam in zip(axes[:, 0], fams):
        g = d[d["family"] == fam].sort_values("kg_CO2")
        y = np.arange(len(g))
        ax.barh(y, g["kg_CO2"], color=[plotting.METHOD_COLORS.get(m, "#777") for m in g["method"]])
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels([plotting.model_label(r, with_arch=(fam == "vit")) for _, r in g.iterrows()])
        ax.set_title(f"{'ResNet-50' if fam == 'cnn' else 'ViT'}: {g['backend'].iloc[0]}, bs={int(g['batch_size'].iloc[0])}")
        ax.set_xlabel(f"Net CO$_2$ saved over {H} years (kg)")
        lo = IMP["daly_per_kg_co2"]["low"]
        sec = ax.secondary_xaxis("top", functions=(lambda x, f=lo: x * f, lambda x, f=lo: x / f))
        sec.xaxis.set_major_formatter(plotting.plt.FuncFormatter(lambda v, _: "0" if v == 0 else f"{v:.1e}"))
        sec.set_xlabel(f"DALYs averted (damage factor {lo:.1e}/kg; x{IMP['daly_per_kg_co2']['high'] / lo:.1f} at {IMP['daly_per_kg_co2']['high']:.1e})")
    handles = [plotting.plt.Rectangle((0, 0), 1, 1, color=c) for m, c in plotting.METHOD_COLORS.items() if (d["method"] == m).any()]
    labels = [plotting.METHOD_LABELS[m] for m in plotting.METHOD_COLORS if (d["method"] == m).any()]
    fig.legend(handles, labels, loc="lower center", ncol=min(3, len(labels)), frameon=False,
               bbox_to_anchor=(0.5, -0.02 - 0.03 * (len(labels) > 3)))
    fig.suptitle(f"{sc_label}; {mod} ({', '.join(sorted(set(d['datasets'])))}); net of compression energy")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return plotting.save(fig, f"impact_{sc}_{H}y")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        config.enable_dry_run()
    par = results.read_csv(config.RESULTS_ROOT / "parity" / "parity.csv")
    if par.empty:
        sys.exit("results_v2/parity/parity.csv is missing or empty: run parity_analysis.py first")
    cc = results.env().get("codecarbon_carbon_intensity_g_per_kWh_median", np.nan)
    cc = float(cc) if cc is not None else np.nan
    df = build(par, cc)
    out = config.RESULTS_ROOT / "impact"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "impact.csv", index=False)
    figs = figure(df) if not df.empty else []
    print(f"[impact] {len(df)} rows -> {out / 'impact.csv'}; figures: {[str(p) for p in figs]}")


if __name__ == "__main__":
    main()
