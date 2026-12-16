"""Area-weighted mountain summaries of exported sampled-cloud diagnostics."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


ANNUAL = "annual_model_cloud_fraction"
DAY = "day_model_cloud_fraction"
NIGHT = "night_model_cloud_fraction"
BELOW = "lowest_level_substitution_share"
HEIGHT = "dsm_height_m"
CLASS = "mountain_class"


def spherical_pixel_areas(grid):
    """Pixel areas in km² on an explicitly assumed 6,371 km sphere."""
    rows, cols = grid["shape"]
    a, b, c, d, e, f = grid["transform"]
    if grid["crs"] != "EPSG:4326" or b != 0 or d != 0 or a <= 0 or e >= 0:
        raise ValueError("summaries require a north-up EPSG:4326 pixel-area grid")
    edges = np.deg2rad(f + e * np.arange(rows + 1))
    if np.max(np.abs(edges)) > np.pi / 2:
        raise ValueError("latitude outside the geographic domain")
    per_row = 6371.0**2 * np.deg2rad(a) * (np.sin(edges[:-1]) - np.sin(edges[1:]))
    return np.broadcast_to(per_row[:, None], (rows, cols))


def _mean(values, mask, areas):
    ok = mask & np.isfinite(values)
    if not ok.any():
        return None
    return float(np.average(values[ok], weights=areas[ok]))


def summarize(product_dir, label):
    product_dir = Path(product_dir)
    manifest = json.loads((product_dir / "manifest.json").read_text())
    if manifest["metadata"]["quantity_kind"] != "model_cloud_fraction_diagnostic":
        raise ValueError("expected a sampled model cloud fraction diagnostic")
    with np.load(product_dir / "summary.npz", allow_pickle=False) as source:
        layers = {k: source[k] for k in source.files}
    required = [ANNUAL, DAY, NIGHT, BELOW, HEIGHT, CLASS]
    required += [f"monthly_model_cloud_fraction_{m:02}" for m in range(1, 13)]
    if any(k not in layers for k in required):
        raise ValueError("required diagnostic layer missing")
    grid = manifest["grid"]
    if any(layers[k].shape != tuple(grid["shape"]) for k in required):
        raise ValueError("grid/layer shape mismatch")
    area = spherical_pixel_areas(grid)
    terrain = np.isfinite(layers[HEIGHT])
    mountain = terrain & (layers[CLASS] > 0)
    # A single fixed spatial domain makes monthly and diel means comparable.
    common = terrain.copy()
    for key in required:
        common &= np.isfinite(layers[key])
    mountain_common = mountain & common
    if not mountain_common.any():
        raise ValueError("no mountain pixels with common support")
    measures = {
        "annual_model_cloud_fraction": ANNUAL,
        "day_model_cloud_fraction": DAY,
        "night_model_cloud_fraction": NIGHT,
        "lowest_level_substitution_share": BELOW,
    }
    stats = {
        "label": label,
        "tile_bounds": {
            "west": grid["transform"][2],
            "east": grid["transform"][2] + grid["transform"][0] * grid["shape"][1],
            "north": grid["transform"][5],
            "south": grid["transform"][5] + grid["transform"][4] * grid["shape"][0],
        },
        "terrain_pixels": int(terrain.sum()),
        "mountain_pixels": int(mountain.sum()),
        "mountain_common_pixels": int(mountain_common.sum()),
        "mountain_common_area_km2_sphere": float(area[mountain_common].sum()),
        "mountain_common_area_share": float(area[mountain_common].sum() / area[mountain].sum()),
        "all_terrain_annual_model_cloud_fraction": _mean(layers[ANNUAL], common, area),
        **{k: _mean(layers[v], mountain_common, area) for k, v in measures.items()},
    }
    stats["night_minus_day_model_cloud_fraction"] = (
        stats["night_model_cloud_fraction"] - stats["day_model_cloud_fraction"])
    monthly = [{
        "label": label, "month": m, "mountain_pixels": int(mountain_common.sum()),
        "mountain_area_km2_sphere": stats["mountain_common_area_km2_sphere"],
        "model_cloud_fraction": _mean(layers[f"monthly_model_cloud_fraction_{m:02}"], mountain_common, area),
    } for m in range(1, 13)]
    elevation = []
    first = int(np.floor(layers[HEIGHT][mountain_common].min() / 250)) * 250
    last = int(np.floor(layers[HEIGHT][mountain_common].max() / 250)) * 250
    for lo in range(first, last + 1, 250):
        mask = mountain_common & (layers[HEIGHT] >= lo) & (layers[HEIGHT] < lo + 250)
        if not mask.any():
            continue
        elevation.append({
            "label": label, "dsm_lo_m": lo, "dsm_hi_m": lo + 250,
            "pixels": int(mask.sum()), "area_km2_sphere": float(area[mask].sum()),
            **{k: _mean(layers[v], mask, area) for k, v in measures.items()},
        })
    stats["peak_month"] = max(monthly, key=lambda r: r["model_cloud_fraction"])["month"]
    peak = max(elevation, key=lambda r: r["annual_model_cloud_fraction"])
    stats["peak_elevation_band_m"] = [peak["dsm_lo_m"], peak["dsm_hi_m"]]
    stats["monthly"] = monthly
    stats["by_elevation"] = elevation
    return stats, {"layers": layers, "grid": grid, "mountain_mask": mountain_common}


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_figure(results, maps, path, period_label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    n = len(results)
    fig, axes = plt.subplots(n, 3, figsize=(14.8, 4.3 * n + 1.1), squeeze=False)
    fig.subplots_adjust(top=.87, bottom=.16, left=.065, right=.97, hspace=.42, wspace=.42)
    vmax = max(float(np.nanmax(d["layers"][ANNUAL][d["mountain_mask"]])) for d in maps)
    vmax = np.ceil(vmax * 20) / 20
    colors = ["#126b9a", "#b85b25", "#557c42"]
    for i, (row, data) in enumerate(zip(results, maps)):
        ax_map, ax_month, ax_height = axes[i]
        b, g, mask = data["layers"], data["grid"], data["mountain_mask"]
        a, _, west, _, e, north = g["transform"]
        ys, xs = np.where(np.isfinite(b[HEIGHT]))
        r0, r1 = max(0, ys.min()-20), min(g["shape"][0], ys.max()+21)
        c0, c1 = max(0, xs.min()-20), min(g["shape"][1], xs.max()+21)
        sl = np.s_[r0:r1, c0:c1]
        extent = (west+a*c0, west+a*c1, north+e*r1, north+e*r0)
        background = np.where(np.isfinite(b[HEIGHT][sl]), .88, np.nan)
        ax_map.imshow(background, extent=extent, cmap="gray", vmin=0, vmax=1)
        values = np.where(mask, b[ANNUAL], np.nan)[sl]
        im = ax_map.imshow(values, extent=extent, vmin=0, vmax=vmax, cmap="viridis")
        x = west + a * (np.arange(c0, c1) + .5)
        y = north + e * (np.arange(r0, r1) + .5)
        ax_map.contour(x, y, b[HEIGHT][sl], levels=np.arange(500, 2500, 500),
                       colors="white", linewidths=.45, alpha=.65)
        ax_map.set_aspect(1 / np.cos(np.deg2rad((extent[2]+extent[3])/2)))
        ax_map.set_title(row["label"] + "\nAnnual mean over mountain pixels", fontsize=10)
        ax_map.set_xlabel("Longitude (°E)")
        ax_map.set_ylabel("Latitude (°N)")
        ax_map.xaxis.set_major_locator(MaxNLocator(4))
        ax_map.yaxis.set_major_locator(MaxNLocator(4))
        fig.colorbar(im, ax=ax_map, fraction=.045, pad=.03, label="Model cloud fraction")
        months = row["monthly"]
        ax_month.plot([r["month"] for r in months], [r["model_cloud_fraction"] for r in months],
                      marker="o", color=colors[i % len(colors)], linewidth=2, markersize=4)
        ax_month.set(xlim=(.5, 12.5), ylim=(0, None), xticks=[1, 3, 5, 7, 9, 12],
                     xlabel="Month", ylabel="Model cloud fraction",
                     title="Seasonal pattern · mountain area mean")
        ax_month.grid(axis="y", alpha=.2)
        elevations = row["by_elevation"]
        z = [(r["dsm_lo_m"] + r["dsm_hi_m"]) / 2 for r in elevations]
        for metric, label, color, style in [
            (ANNUAL, "Annual", "#263746", "-"),
            (DAY, "Day", "#cd761b", "--"), (NIGHT, "Night", "#6c4e9a", ":")]:
            ax_height.plot([r[metric] for r in elevations], z, label=label, color=color,
                           linestyle=style, marker="o", markersize=3)
        ax_height.set(xlim=(0, None), xlabel="Model cloud fraction",
                      ylabel="DSM elevation band centre (m)",
                      title="250 m elevation bands · mountain pixels")
        ax_height.grid(alpha=.2)
        ax_height.legend(fontsize=8, loc="best", frameon=False)
        for ax in (ax_month, ax_height):
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Kiri | Mountain cloud diagnostics from real model data", y=.98,
                 x=.065, ha="left", fontsize=18, weight="bold")
    fig.text(.065, .935, period_label + " · DSM surface · sparse scheduled snapshots · all cloud phases",
             ha="left", fontsize=10, color="#41505c")
    fig.text(.065, .043,
             "Kapos classes 1–6; grey land is outside the mountain mask. Area means use spherical pixel weights.\n"
             "Monthly sample means are weighted by calendar month length; day and night strata are weighted separately.\n"
             "Cloud fraction is an uncalibrated model diagnostic; it does not give fog-event probability or duration.",
             ha="left", fontsize=9, color="#41505c")
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def run(product_dirs, labels, output, figure=False):
    if len(product_dirs) != len(labels):
        raise ValueError("each product needs one label")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    results, maps = [], []
    periods = set()
    for product, label in zip(product_dirs, labels):
        result, data = summarize(product, label)
        manifest = json.loads((Path(product) / "manifest.json").read_text())
        periods.add(json.dumps(manifest["metadata"].get("source_period"), sort_keys=True))
        results.append(result)
        maps.append(data)
    report = {
        "schema_version": "kiri.mountain_area_summary.v1",
        "quantity_kind": "model_cloud_fraction_diagnostic",
        "mountain_definition": "source Kapos classes 1–6; source slope and relief computed at 30 arcsec with tile-truncated 7 km relief",
        "area_weighting": "Spherical pixel area; assumed radius 6371 km; common finite domain across monthly and diel metrics",
        "temporal_aggregation": "Monthly sample means weighted by days in each month of a non-leap year / 365. Day and night are averaged within each month and then weighted separately. Annual is neither a simple mean of all 3840 snapshots nor the arithmetic mean of the annual day and night metrics.",
        "height_definition": "Copernicus GLO-90 DSM absolute elevation, not height above ground",
        "interpretation": "Descriptive model outputs for the tile; no observed fog accuracy or regional hypothesis test",
        "tiles": results,
    }
    (output / "mountain_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    _write_csv(output / "monthly_mountain_means.csv", [m for r in results for m in r["monthly"]])
    _write_csv(output / "elevation_mountain_means.csv", [m for r in results for m in r["by_elevation"]])
    if figure:
        if len(periods) != 1:
            raise ValueError("comparison figure requires one common source period")
        period = json.loads(next(iter(periods)))
        label = f"{period['start_year']}–{period['end_year']}" if period else "Source period in manifest"
        make_figure(results, maps, output / "mountain_real_data.png", label)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--product", action="append", required=True)
    parser.add_argument("--label", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--figure", action="store_true")
    args = parser.parse_args()
    result = run(args.product, args.label, args.output, args.figure)
    print(json.dumps({"tiles": len(result["tiles"]), "output": args.output}))
