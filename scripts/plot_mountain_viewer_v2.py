"""Show static terrain and corrected cloud day/night contrast as distinct layers."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from kiri.product_export import validate_grid


TILES = (("N38E138", "North Sado tile"), ("N30E130", "Yakushima-area tile"))
DIFFERENCE = "night_minus_day_model_cloud_fraction"


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_figure(product_root, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, Normalize
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    root, output = Path(product_root), Path(output)
    records = []
    for tile, label in TILES:
        cloud_root, terrain_root = root / "cloud" / tile, root / "terrain" / tile
        manifest = json.loads((cloud_root / "manifest.json").read_text())
        audit = json.loads((cloud_root / "diel_reaggregation_audit.json").read_text())
        report = json.loads((terrain_root / "terrain_report.json").read_text())
        grid = validate_grid(manifest["grid"])
        if audit["status"] != "passed" or audit["tile"] != tile:
            raise ValueError("verified diel correction is required: " + tile)
        if (grid != validate_grid(report["terrain_definition"]["grid"])
                or manifest["metadata"]["source_period"] != audit["source_period"]
                or audit["source_period"] != report["source_period"]):
            raise ValueError("cloud and terrain grids or source periods differ: " + tile)
        for name, audit_key in (("manifest.json", "new_manifest_sha256"), ("summary.npz", "new_npz_sha256")):
            source_hash = _sha256(cloud_root / name)
            if source_hash != audit[audit_key] or source_hash != report["source_files"][name]["sha256"]:
                raise ValueError("input identity differs from its correction/terrain receipt: " + tile)
        with np.load(cloud_root / "summary.npz", allow_pickle=False) as cloud:
            difference = cloud[DIFFERENCE]
            mountain_mask = ((cloud["mountain_class"] > 0) & np.isfinite(cloud["dsm_height_m"])
                             & np.isfinite(difference))
        with np.load(terrain_root / "terrain.npz", allow_pickle=False) as terrain:
            position = terrain["terrain_position_class"]
            analysis_mask = terrain["terrain_analysis_mask"]
        if analysis_mask.dtype != bool or position.shape != difference.shape or not analysis_mask.any():
            raise ValueError("invalid terrain analysis mask")
        if not np.isin(position[analysis_mask], [1, 2, 3]).all():
            raise ValueError("relative terrain classes must be 1, 2 or 3")
        if not np.isfinite(difference[mountain_mask]).all() or not mountain_mask.any():
            raise ValueError("no finite mountain day/night contrast")
        means = [row for row in audit["comparison"]
                 if row["domain"] == "mountain" and row["indicator"] == DIFFERENCE]
        if len(means) != 1 or means[0]["pixels"] != int(mountain_mask.sum()):
            raise ValueError("mountain mask differs from the comparison receipt")
        # Use the same supported-terrain window in both rows. Tiny, unsupported
        # mountain fragments elsewhere in the geographic tile do not set the zoom.
        # The receipt means below still refer to all mountain pixels in that tile.
        rows, cols = np.where(analysis_mask)
        shape = grid["shape"]
        r0, r1 = max(0, rows.min()-12), min(shape[0], rows.max()+13)
        c0, c1 = max(0, cols.min()-12), min(shape[1], cols.max()+13)
        a, b, west, d, e, north = grid["transform"]
        if b != 0 or d != 0 or a <= 0 or e >= 0:
            raise ValueError("north-up geographic grids are required")
        records.append({
            "tile": tile, "label": label, "period": audit["source_period"], "means": means[0],
            "position": np.where(analysis_mask, position, np.nan)[r0:r1, c0:c1],
            "difference": np.where(mountain_mask, difference, np.nan)[r0:r1, c0:c1],
            "extent": (west+a*c0, west+a*c1, north+e*r1, north+e*r0),
            "terrain_pixels": int(analysis_mask.sum()), "mountain_pixels": int(mountain_mask.sum()),
            "displayed_mountain_pixels": int(mountain_mask[r0:r1, c0:c1].sum()),
            "terrain_definition": report["terrain_definition"],
            "cloud_npz_sha256": audit["new_npz_sha256"],
            "terrain_npz_sha256": _sha256(terrain_root / "terrain.npz"),
            "diel_audit_sha256": _sha256(cloud_root / "diel_reaggregation_audit.json"),
        })
    periods = {json.dumps(record["period"], sort_keys=True) for record in records}
    if len(periods) != 1:
        raise ValueError("the figure requires one common cloud source period")
    definitions = {(r["terrain_definition"]["classification_radius_m"],
                    r["terrain_definition"]["classification_z_threshold"]) for r in records}
    if len(definitions) != 1:
        raise ValueError("the relative terrain classification must have one common definition")
    radius, threshold = next(iter(definitions))
    maximum = max(float(np.nanmax(np.abs(record["difference"]))) for record in records)
    bound = max(.005, math.ceil(maximum/.005)*.005)
    cloud_norm = Normalize(vmin=-bound, vmax=bound)
    cloud_cmap = LinearSegmentedColormap.from_list("night_day", ["#2166ac", "#f7f7f7", "#b35806"])
    cloud_cmap.set_bad((1, 1, 1, 0))
    terrain_colours = ("#3b7ba8", "#d2d9dc", "#ca7a27")
    terrain_cmap = ListedColormap(terrain_colours)
    terrain_cmap.set_bad((1, 1, 1, 0))
    terrain_norm = BoundaryNorm([.5, 1.5, 2.5, 3.5], 3)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig = plt.figure(figsize=(12.8, 11.6), facecolor="white")
    panels = fig.add_gridspec(2, 2, left=.075, right=.97, bottom=.22, top=.86, wspace=.24, hspace=.34)
    for column, record in enumerate(records):
        extent = record["extent"]
        for row, (values, cmap, norm) in enumerate(((record["position"], terrain_cmap, terrain_norm),
                                                   (record["difference"], cloud_cmap, cloud_norm))):
            ax = fig.add_subplot(panels[row, column])
            ax.imshow(values, extent=extent, origin="upper", cmap=cmap, norm=norm, interpolation="nearest")
            ax.set_aspect(1/np.cos(np.deg2rad((extent[2]+extent[3])/2)))
            letter = "AB"[column] if row == 0 else "CD"[column]
            title = (f'{letter}  {record["label"]} · {record["tile"]}\nStatic relative terrain position'
                     if row == 0 else f'{letter}  Corrected night − day model cloud fraction')
            ax.set_title(title, fontsize=10.5, pad=10)
            ax.set_xlabel("Longitude (°E)")
            ax.set_ylabel("Latitude (°N)")
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.ticklabel_format(style="plain", useOffset=False)
            scope = "Terrain analysis mask" if row == 0 else "Mountain mask"
            ax.text(.025, .025, scope, transform=ax.transAxes, fontsize=8, color="#263746",
                    bbox={"facecolor": "white", "alpha": .9, "edgecolor": "none", "pad": 2})
    fig.legend([Patch(facecolor=colour) for colour in terrain_colours],
               ["Relative low", "Relative middle", "Relative high"],
               ncol=3, frameon=False, loc="center", bbox_to_anchor=(.52, .553), fontsize=9.5)
    fig.text(.52, .532, f'{radius:g} m neighbourhood · standardized relative-height boundaries −{threshold:g} and +{threshold:g}',
             ha="center", fontsize=9, color="#526575")
    colour_axis = fig.add_axes([.28, .146, .49, .015])
    colourbar = fig.colorbar(ScalarMappable(norm=cloud_norm, cmap=cloud_cmap), cax=colour_axis,
                            orientation="horizontal", ticks=[-bound, -bound/2, 0, bound/2, bound])
    colourbar.set_label("Night − day model cloud fraction · common zero-centred scale", fontsize=9.5, labelpad=5)
    colourbar.ax.tick_params(labelsize=9)
    fig.text(.25, .153, "Day higher", ha="right", va="center", fontsize=9, color="#2166ac")
    fig.text(.80, .153, "Night higher", ha="left", va="center", fontsize=9, color="#b35806")

    period = records[0]["period"]
    fig.suptitle("Terrain context and corrected day–night contrast", x=.075, y=.98,
                 ha="left", fontsize=19, weight="bold", color="#203442")
    fig.text(.075, .941,
             f'{period["start_year"]}–{period["end_year"]} sampled cloud diagnostics · static DSM terrain · two distinct indicators',
             fontsize=10.5, color="#526575")
    fig.text(.52, .087, "Area-weighted mountain mean of night − day (v1 → v2)",
             ha="center", fontsize=9.5, color="#344a59")
    for x, record in zip((.075, .545), records):
        mean = record["means"]
        fig.text(x, .064, f'{record["label"]}:  {mean["old_mean"]:+.9f} → {mean["corrected_mean"]:+.9f}',
                 fontsize=9.5, color="#263746")
    fig.text(.075, .022,
             "Maps share the supported-terrain extent; cloud colours show mountain pixels within that window. Means use all mountain pixels in each tile.\n"
             "Terrain and cloud contrast are separate indicators. Model diagnostics; observed fog and causal terrain effects are not established here.",
             fontsize=8.7, color="#526575")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, facecolor="white", metadata={
        "Description": "Static relative terrain on the supported analysis mask and corrected night-minus-day model cloud fraction on mountain pixels; common symmetric cloud scale.",
        "Source": json.dumps([{key: record[key] for key in ("tile", "cloud_npz_sha256", "terrain_npz_sha256", "diel_audit_sha256")}
                              for record in records]),
    })
    plt.close(fig)
    return {"path": str(output), "size_bytes": output.stat().st_size,
            "cloud_colour_limits": [-bound, bound],
            "tiles": [{key: record[key] for key in ("tile", "terrain_pixels", "mountain_pixels", "displayed_mountain_pixels", "means")} for record in records]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--product-root", required=True)
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args()
    print(json.dumps(make_figure(arguments.product_root, arguments.output), indent=2))
