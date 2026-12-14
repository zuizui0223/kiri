"""Render saved held-out predictions/metrics only; never fit or choose a model."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


STYLES = {
    "raw_cf": ("Raw ERA5 cloud fraction", "#7c8794", "o"),
    "train_prevalence": ("Training prevalence", "#222222", "D"),
    "logistic_height": ("Height + season/day-night", "#3973ac", "s"),
    "logistic_thermo": ("Thermodynamic logistic", "#a45899", "^"),
    "hgb_thermo": ("Thermodynamic boosting", "#168374", "P"),
}


def render(results, out):
    results, out = Path(results), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(results / "region_metrics.csv", dtype={"period": str})
    data = metrics.loc[metrics.view.eq("region_temporal")].copy()
    if data.empty:
        raise ValueError("no primary held-out region/year metrics")
    regions = sorted(data.region.unique())
    periods = ["2005", "2018", "all"]
    models = [m for m in STYLES if m in set(data.model)]
    if data.duplicated(["period", "model", "region"]).any():
        raise ValueError("ambiguous region metrics")
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 6.3), sharey=True, sharex=True)
    fig.patch.set_facecolor("#ffffff")
    xmax = min(1., max(.15, float(data.brier.max()) * 1.12))
    offsets = np.linspace(-.26, .26, len(models))
    for ax, period in zip(axes, periods):
        for index in range(len(regions)):
            if index % 2 == 0:
                ax.axhspan(index - .43, index + .43, color="#f0f3f6", zorder=0)
        part = data.loc[data.period.eq(period)]
        for offset, model in zip(offsets, models):
            label, color, marker = STYLES[model]
            q = part.loc[part.model.eq(model)].set_index("region").reindex(regions)
            ax.scatter(q.brier, np.arange(len(regions)) + offset, color=color,
                       marker=marker, s=42, edgecolor="white", linewidth=.45, zorder=3)
        ax.set_title("Both withheld years" if period == "all" else period, fontsize=12, pad=13)
        ax.set_xlim(-.01, xmax)
        ax.set_ylim(len(regions)-.55, -.55)
        ax.set_yticks(np.arange(len(regions)), labels=regions)
        ax.set_xlabel("Brier score  (lower is better)", fontsize=10)
        ax.grid(axis="x", color="#dbe1e8", linewidth=.6)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=10, length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    handles = [Line2D([0], [0], color=STYLES[m][1], marker=STYLES[m][2],
                      linestyle="none", markersize=7, label=STYLES[m][0]) for m in models]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(.52, .035), fontsize=10)
    fig.suptitle("Transfer to a withheld region and withheld year", fontsize=17,
                 fontweight="bold", x=.09, ha="left", y=.97)
    fig.text(.09, .91, "Same supported fog-proxy reports for all candidates; tuning uses only 1995 and 2015.",
             fontsize=10.5, color="#485564")
    fig.text(.09, .006, "Rockies: unsupported ground heights. Taiwan: no withheld-year reports. Blank rows: no evaluable reports. Conditional station fog proxies.",
             fontsize=8.5, color="#536170")
    fig.subplots_adjust(left=.12, right=.98, top=.83, bottom=.24, wspace=.16)
    for ext in ["png", "svg"]:
        fig.savefig(out / f"heldout_brier.{ext}", dpi=170, facecolor="white")
    svg = out / "heldout_brier.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    render(args.results, args.out)
