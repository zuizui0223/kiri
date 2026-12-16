"""Reproducible, explicitly synthetic mountain-contact product demonstration.

This creates a hypothetical terrain and three interval-constant cloud layers.
Neither its location labels nor its scores constitute observed mountain fog.
"""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from kiri.core import contact_probability
from scripts.export_fog_product import run as export_product


def make_demo(out, *, cog=False, figure=False):
    out = Path(out).absolute()
    if out.exists():
        raise FileExistsError("choose a new demo output directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 48
    axis = np.linspace(-2, 2, n)
    x, y = np.meshgrid(axis, axis[::-1])
    terrain = 300 + 1300 * np.exp(-.5 * ((x/1.0)**2 + (y/1.2)**2))
    domain = x**2 + y**2 < 7
    unknown = (x < -1.1) & (y > 1.1)
    grid = dict(shape=[n, n], crs="EPSG:4326",
                transform=[.04/n, 0, 138, 0, -.04/n, 37.04])
    windows = [
        ("00:00", "01:00", 800, 1100),
        ("01:00", "02:00", 950, 1300),
        ("04:00", "06:00", 1100, 1400),
    ]
    outputs = []
    with tempfile.TemporaryDirectory(prefix="mountain-demo-", dir=out.parent) as temporary:
        stage = Path(temporary)
        for height in [.2, 30.]:
            tag = "height_" + str(height).replace(".", "p") + "m"
            inputs = stage / "inputs" / tag
            inputs.mkdir(parents=True)
            np.savez_compressed(inputs / "terrain.npz", terrain_elevation_m=terrain,
                                domain_mask=domain)
            slots = []
            for index, (start, end, base, top) in enumerate(windows):
                score = contact_probability(terrain + height, base, top, 60)
                score = np.where(unknown | ~domain, np.nan, score)
                source = np.where(np.isfinite(score), "weather_only", "unresolved")
                name = f"slot_{index}.npz"
                np.savez_compressed(inputs / name, probability=score, source=source)
                slots.append(dict(start="2026-01-01T" + start + ":00Z",
                                  end="2026-01-01T" + end + ":00Z", file=name))
            metadata = dict(
                quantity_kind="geometric_contact_score", status="synthetic_demo",
                target_definition="Hypothetical outdoor cloud-layer contact; Gaussian shared layer-height error, not measured fog",
                terrain_kind="bare_earth_dem", height_reference="above_bare_earth",
                height_m=height, vertical_datum="synthetic common height datum",
                terrain_source="analytic synthetic mountain, 300-1600 m",
                native_support="one hypothetical atmospheric column; no observed fine-grid information",
                model_version="kiri-product-demo-1.0", validation_scope="numerical and output-format demonstration only",
                input_time_support="interval_mean", period_start="2026-01-01T00:00:00Z",
                period_end="2026-01-01T06:00:00Z",
                scenario="Cloud geometry is constant within each supplied interval; 02:00-04:00 is missing.",
            )
            specification = dict(metadata=metadata, grid=grid,
                                 domain_mask_file="terrain.npz", slots=slots)
            path = inputs / "input.json"
            path.write_text(json.dumps(specification, ensure_ascii=False, indent=2) + "\n")
            export_product(path, stage / "products" / tag, cog=cog,
                           points=[(24, 24), (24, 8), (3, 3), (0, 0)])
            outputs.append("products/" + tag)
        summary = dict(status="synthetic_demo_not_empirical_validation", heights_m=[.2, 30.],
                       indicators_per_height=12, simulated_period_hours=6,
                       scheduled_input_hours=4, omitted_unresolved_hours=2,
                       products=outputs, cog=bool(cog))
        (stage / "demo_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        if figure:
            draw_preview(stage, terrain, domain, axis, windows)
        if out.exists():
            raise FileExistsError("demo output appeared during generation")
        stage.rename(out)
    return {"directory": str(out), **summary}


def draw_preview(root, terrain, domain, axis, windows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with np.load(root / "products" / "height_0p2m" / "summary.npz") as data:
        mean = data["mean_contact_score_resolved"]
        coverage = data["coverage"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#e8e8e8")
    image = axes[0, 0].imshow(np.where(domain, terrain, np.nan), extent=[-2, 2, -2, 2],
                              origin="upper", cmap=cmap)
    axes[0, 0].set_title("A. Hypothetical mountain terrain")
    fig.colorbar(image, ax=axes[0, 0], label="Terrain height (m)", shrink=.8)
    axes[0, 0].set_xlabel("Illustrative horizontal coordinate")
    axes[0, 0].set_ylabel("Illustrative horizontal coordinate")
    section = terrain[len(terrain)//2]
    ax = axes[0, 1]
    ax.fill_between(axis, 0, section, color="#526849", alpha=.8, label="Terrain")
    for color, (start, end, base, top) in zip(["#4b8bbe", "#e1a32e", "#b56aaa"], windows):
        ax.fill_between(axis, np.maximum(section, base), top, where=section < top,
                        color=color, alpha=.22, label=f"Layer {start}-{end}")
    ax.plot(axis, section, color="#233c20", linewidth=1.5)
    ax.set(xlabel="Illustrative cross-section", ylabel="Height (m)", ylim=(0, 1900),
           title="B. Cloud layers intersect different slopes")
    ax.legend(fontsize=8, loc="upper left")
    for ax, values, title, label in [
        (axes[1, 0], mean, "C. Mean geometric contact score", "Score (not calibrated fog probability)"),
        (axes[1, 1], coverage, "D. Time coverage of the 6-hour window", "Fraction with resolved input"),
    ]:
        image = ax.imshow(values, extent=[-2, 2, -2, 2], origin="upper", cmap=cmap, vmin=0, vmax=1)
        ax.set_title(title)
        ax.set_xlabel("Illustrative horizontal coordinate")
        fig.colorbar(image, ax=ax, label=label, shrink=.8)
    fig.suptitle("Kiri mountain product interface — SYNTHETIC DEMONSTRATION\n"
                 "3 cloud intervals; 2 missing hours; outdoor height 0.2 m", fontsize=14)
    fig.savefig(root / "mountain_product_demo.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cog", action="store_true")
    parser.add_argument("--figure", action="store_true", help="requires matplotlib")
    args = parser.parse_args()
    print(json.dumps(make_demo(args.out, cog=args.cog, figure=args.figure), allow_nan=False))
