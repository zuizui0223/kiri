"""Plot supported terrain classes and a fixed-cohort model height comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


TILES = (("N38E138", "North Sado tile"), ("N30E130", "Yakushima-area tile"))


def make_figure(terrain_root, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    root, output = Path(terrain_root), Path(output)
    records = []
    for tile, name in TILES:
        report = json.loads((root / tile / "terrain_report.json").read_text())
        aliasing = json.loads((root / "height_aliasing" / tile / "height_aliasing_report.json").read_text())
        if aliasing["status"] != "computed":
            raise ValueError("height-standardized comparison is not available: " + tile)
        if aliasing["source_period"] != report["source_period"]:
            raise ValueError("source periods differ")
        if aliasing["grid"] != report["terrain_definition"]["grid"]:
            raise ValueError("source grids differ")
        with np.load(root / tile / "terrain.npz", allow_pickle=False) as archive:
            classes = archive["terrain_position_class"]
            mask = archive["terrain_analysis_mask"]
        if classes.shape != tuple(aliasing["grid"]["shape"]) or mask.dtype != bool:
            raise ValueError("invalid terrain map shape or mask")
        if not mask.any() or not np.isin(classes[mask], [1, 2, 3]).all():
            raise ValueError("unsupported terrain class in analysis domain")
        annual = next(row for row in aliasing["metrics"] if row["metric"] == "annual_model_cloud_fraction")
        records.append({"tile": tile, "name": name, "report": report, "aliasing": aliasing,
                        "annual": annual, "classes": classes, "mask": mask})
    periods = {json.dumps(record["report"]["source_period"], sort_keys=True) for record in records}
    if len(periods) != 1:
        raise ValueError("comparison requires one source period")
    period = records[0]["report"]["source_period"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig = plt.figure(figsize=(12.5, 9.5), facecolor="white")
    top = fig.add_gridspec(1, 2, left=.075, right=.965, bottom=.56, top=.88, wspace=.25)
    colors = ("#3b7ba8", "#d2d9dc", "#ca7a27")
    cmap = ListedColormap(colors)
    cmap.set_bad((1, 1, 1, 0))
    norm = BoundaryNorm([.5, 1.5, 2.5, 3.5], 3)
    for i, record in enumerate(records):
        ax = fig.add_subplot(top[0, i])
        grid, mask = record["aliasing"]["grid"], record["mask"]
        a, _, west, _, e, north = grid["transform"]
        rows, cols = np.where(mask)
        r0, r1 = max(0, rows.min() - 12), min(grid["shape"][0], rows.max() + 13)
        c0, c1 = max(0, cols.min() - 12), min(grid["shape"][1], cols.max() + 13)
        extent = (west + a * c0, west + a * c1, north + e * r1, north + e * r0)
        values = np.where(mask, record["classes"], np.nan)[r0:r1, c0:c1]
        ax.imshow(values, extent=extent, cmap=cmap, norm=norm, interpolation="nearest")
        ax.set_aspect(1 / np.cos(np.deg2rad((extent[2] + extent[3]) / 2)))
        ax.set_title(record["name"] + " · " + record["tile"], fontsize=12, pad=10)
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.ticklabel_format(useOffset=False, style="plain")
        ax.text(.02, .02, f'{record["report"]["domain"]["terrain_analysis_area_km2"]:.1f} km² supported',
                transform=ax.transAxes, fontsize=8.5, color="#263746",
                bbox={"facecolor": "white", "alpha": .9, "edgecolor": "none", "pad": 2})
    fig.legend([Patch(facecolor=color) for color in colors],
               ["Relative low", "Relative middle", "Relative high"],
               ncol=3, frameon=False, loc="center", bbox_to_anchor=(.52, .50), fontsize=10)
    fig.text(.52, .475, "2 km neighbourhood · standardized relative height thresholds −1 and +1",
             ha="center", fontsize=9, color="#4a5a65")

    ax = fig.add_axes([.13, .17, .80, .24])
    positions = np.array([0, 1.4])
    width = .30
    raw = np.array([r["annual"]["raw_high_minus_low"] for r in records]) * 1e4
    standardized = np.array([r["annual"]["standardized_high_minus_low"] for r in records]) * 1e4
    raw_bars = ax.bar(positions - width / 2, raw, width=width, color="#344a59",
                      label="Original DSM heights", zorder=3)
    fixed_bars = ax.bar(positions + width / 2, standardized, width=width, color="#328f8b",
                        label="Re-evaluated at 50 m bin centres", zorder=3)
    for bars in (raw_bars, fixed_bars):
        for bar in bars:
            value = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, value + (.12 if value >= 0 else -.12),
                    f"{value:+.2f}", ha="center", va="bottom" if value >= 0 else "top",
                    fontsize=10, color="#243746", weight="bold")
    labels = []
    for record in records:
        match = record["report"]["matched_comparison"]
        labels.append(f'{record["name"]}\n{match["shared_bins"]} shared strata · retained area: '
                      f'high {match["high_retained_area_share"]:.1%}, low {match["low_retained_area_share"]:.1%}')
    ax.set_xticks(positions, labels, fontsize=9)
    ax.set_xlim(-.6, 2)
    ax.set_ylim(min(0, float(raw.min()), float(standardized.min())) - .9,
                max(float(raw.max()), float(standardized.max())) + 1.0)
    ax.set_ylabel("High − low annual model cloud fraction\n(×10⁻⁴)", fontsize=10)
    ax.axhline(0, color="#4a5a65", linewidth=.8, zorder=2)
    ax.grid(axis="y", alpha=.22, zorder=0)
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_title("Same matched pixels / weights within each tile", fontsize=12, pad=14)
    ax.legend(loc="upper right", frameon=False, fontsize=9)

    fig.suptitle("Mountain terrain context and height sensitivity", x=.075, y=.98,
                 ha="left", fontsize=19, weight="bold", color="#203442")
    fig.text(.075, .935,
             f'{period["start_year"]}–{period["end_year"]} model cloud fraction · static DSM terrain · '
             "descriptive model comparison",
             fontsize=10, color="#4a5a65")
    fig.text(.075, .052,
             "Maps show only supported terrain-analysis pixels; ocean, missing values and unsupported windows are omitted.\n"
             "Bars compare two height evaluations of the same model, holding matched pixels, locations, classes and weights fixed.\n"
             "These are restricted matched subsets and are not observed fog contrasts or causal terrain effects.",
             fontsize=9, color="#4a5a65", ha="left")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, facecolor="white",
                metadata={"Description": "Supported relative-terrain maps and same-cohort model cloud fraction "
                                         "contrasts at original versus 50 m bin-centre heights."})
    plt.close(fig)
    return {"path": str(output), "size_bytes": output.stat().st_size,
            "annual_contrasts": [{"tile": r["tile"], **r["annual"]} for r in records]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terrain-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(make_figure(args.terrain_root, args.output), indent=2))
