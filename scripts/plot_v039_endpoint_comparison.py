"""Plot the eight fixed V0.39 endpoint comparisons from committed results.

No model loading or inference. Run from the repository root after the evidence
summary is present. Plot values are MSE reductions in percentage-points squared.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def main():
    root = Path(__file__).resolve().parents[1]
    report = json.loads((root / "docs/evidence/ML_V0_39_evaluation_full.json").read_text())
    contrast = report["primary"]["contrast"]
    groups = ("high1500", "all", "mid500", "low500")
    titles = {"high1500": "High: at least 1,500 m", "all": "All elevations",
              "mid500": "Middle: 500 to below 1,500 m", "low500": "Low: below 500 m"}
    modes = ("all_source", "exclude_target_zone")
    colors = {"all_source": "#166b82", "exclude_target_zone": "#785385"}
    rows = []
    for mode in modes:
        for group in groups:
            key = mode + ":" + group
            data = report["groups"][key]
            rows.append((key, mode, group, data))
    ys = [8, 7, 6, 5, 3, 2, 1, 0]
    labels = [titles[group] + f"  (n={data['sites']})" for _, _, group, data in rows]
    labels[0] += "  PRIMARY"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 6.6), sharey=True)
    settings = (("equal_site_gain", "paired_zone_interval", "Each station has equal weight"),
                ("equal_zone_gain", "equal_zone_interval", "Each geographic zone has equal weight"))
    for ax, (point, interval, title) in zip(axes, settings):
        ax.axhspan(7.57, 8.43, color="#eaf4f7", zorder=0)
        ax.axvline(0, color="#727c86", linewidth=1.0, zorder=0)
        ax.axhline(4, color="#d7dde1", linewidth=0.9)
        for y, (key, mode, group, data) in zip(ys, rows):
            if not data["gate"]:
                ax.text(0, y, "Blocked", va="center", color="#555555")
                continue
            result = data["contrasts"][contrast]
            p = 10000 * result[point]
            lo, hi = [10000 * value for value in result[interval]]
            ax.plot([lo, hi], [y, y], color=colors[mode], linewidth=1.6)
            ax.plot([lo, lo], [y-.08, y+.08], color=colors[mode], linewidth=1.2)
            ax.plot([hi, hi], [y-.08, y+.08], color=colors[mode], linewidth=1.2)
            ax.scatter([p], [y], color=colors[mode], s=52 if key == report["primary"]["group"] else 32, zorder=3)
        ax.set_xlim(-2.4, 3.2)
        ax.set_ylim(-.65, 8.7)
        ax.set_xticks([-2, -1, 0, 1, 2, 3])
        ax.set_title(title, fontsize=11.5, loc="left", pad=14)
        ax.set_xlabel("MSE reduction (percentage-points squared)", labelpad=9)
        ax.grid(axis="x", alpha=.15)
    axes[0].set_yticks(ys, labels)
    axes[0].tick_params(axis="y", length=0, labelsize=10)
    axes[1].tick_params(axis="y", length=0)
    fig.suptitle("V0.39  |  Legacy to documented source endpoint", x=.025, y=.98,
                 ha="left", fontsize=17, fontweight="bold")
    fig.text(.025, .925, f"Identical {report['source_support']['common_sites']}-source cohort; unchanged 2025 target. Positive values favor the documented endpoint.",
             fontsize=10.5, color="#414b54")
    handles = [Line2D([0], [0], color=colors[mode], marker="o", linewidth=1.5,
                     label="All common source stations" if mode == "all_source" else "Target zone excluded from site calibration")
               for mode in modes]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.025, .04), frameon=False,
               ncol=2, fontsize=10)
    fig.text(.025, .018, "Intervals: fixed-model target-zone bootstrap, 2,000 draws. Retrospective benchmark; source-fitting uncertainty is omitted.",
             fontsize=9, color="#414b54")
    fig.subplots_adjust(left=.33, right=.98, bottom=.19, top=.83, wspace=.12)
    dest = root / "docs/figures"
    dest.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        fig.savefig(dest / ("ML_V0_39_endpoint_gain." + suffix), dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
