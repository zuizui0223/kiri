"""Plot observed V0.40 source support; never load or fit a model.

Example:
  python -m scripts.plot_v040_source_support \
    --reference /path/to/v040/reference --screen /path/to/v040/screen \
    --out-prefix docs/figures/ML_V0_40_source_support

Inputs may be CI artifact directories or their reference CSV and screen JSON.
The figure describes the label-stage support ceiling before weather, not a
new fitted source cohort or any target performance measurement.
"""
import argparse
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def input_file(path, name):
    path = pathlib.Path(path)
    return path / name if path.is_dir() else path


def numeric_basis(reference, screen):
    d = pd.read_csv(input_file(reference, "reference_sites.csv.gz"),
        dtype={"STATION": str, "zone": str, "block": str})
    s = json.loads(input_file(screen, "summary.json").read_text())
    if (s.get("status") != "high_source_2019_preweather_support" or
            s.get("year") != 2019 or s.get("baseline_sites") != 74 or
            s.get("planned") != 568 or len(d) != 48 or d.STATION.duplicated().any() or
            not d.year.eq(2019).all() or not d.ELEVATION.ge(1500).all()):
        raise ValueError("locked V0.40 source-screen identity")
    eligible = d.status.eq("ok") & d.ref_ok.eq(True) & d.sparse_known.ge(30)
    if not d.label_eligible.eq(eligible).all():
        raise ValueError("label eligibility replay")
    counts = dict(eligible=int(eligible.sum()),
        partial_insufficient=int((~eligible & d.ref_known.gt(0)).sum()),
        no_known_dense=int((~eligible & d.ref_known.eq(0)).sum()))
    baseline = s["baseline_support"]["dense"]
    potential = s["augmented_support"]["dense"]
    if (sum(counts.values()) != 48 or s["additions_label_eligible"] != counts["eligible"] or
            potential["high_sites"] != baseline["high_sites"] + counts["eligible"] or
            potential["high_positive_sites"] != baseline["high_positive_sites"] +
            int((eligible & d.ref_fog.gt(0)).sum()) or
            s["retrieved"] != int(d.status.eq("ok").sum()) or
            counts != dict(eligible=21, partial_insufficient=15, no_known_dense=12) or
            baseline["high_sites"] != 7 or potential["high_sites"] != 28 or s["gate"] is not False):
        raise ValueError("observed V0.40 support counts changed")
    zones = d.assign(eligible=eligible).groupby("zone").agg(
        planned=("STATION", "size"), eligible=("eligible", "sum")).sort_index()
    return dict(planned=48, retrieved=s["retrieved"], categories=counts,
        baseline_high=baseline["high_sites"], potential_high=potential["high_sites"],
        high_site_gate=30, shortfall=30 - potential["high_sites"],
        baseline_dense_positive_high=baseline["high_positive_sites"],
        potential_dense_positive_high=potential["high_positive_sites"],
        baseline_high_zones=baseline["high_zones"], potential_high_zones=potential["high_zones"],
        baseline_positive_high_zones=baseline["high_positive_zones"],
        potential_positive_high_zones=potential["high_positive_zones"],
        source_screen_passed=s["gate"], potential_total_sites=s["eligible"],
        zones={zone: {key: int(value) for key, value in row.items()} for zone, row in zones.to_dict("index").items()},
        scope="Potential source support before weather; no new models or target performance estimates.")


def plot(reference, screen, out_prefix):
    b = numeric_basis(reference, screen)
    ink, muted = "#16324A", "#586A78"
    teal, blue, orange, gray, red = "#177F75", "#355F8A", "#C28A30", "#ADB6BF", "#B4463C"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
        "axes.labelcolor": ink, "text.color": ink, "xtick.color": muted,
        "ytick.color": ink, "axes.edgecolor": "#C5CED5", "svg.fonttype": "none",
        "svg.hashsalt": "kiri-v040-source-support"})
    fig = plt.figure(figsize=(13.6, 5.6), facecolor="white")
    grid = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.4, 1.0],
        left=.14, right=.97, top=.78, bottom=.25, wspace=.62)
    ax_a = fig.add_subplot(grid[0])
    middle = grid[1].subgridspec(2, 1, height_ratios=[1.65, 1], hspace=.52)
    ax_b, notes = fig.add_subplot(middle[0]), fig.add_subplot(middle[1])
    ax_c = fig.add_subplot(grid[2])
    fig.text(.035, .945, "V0.40  |  Source enrichment stopped before weather", fontsize=18, weight="bold")
    fig.text(.035, .885,
        "2019 documented GHCNh  ·  48 preselected stations at ≥1,500 m  ·  retrospective source enrichment",
        fontsize=11, color=muted)

    def style(ax):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=8)
        ax.grid(axis="x", color="#E7ECEF", linewidth=.7)
        ax.set_axisbelow(True)

    style(ax_a)
    values = [b["categories"][name] for name in ("eligible", "partial_insufficient", "no_known_dense")]
    ax_a.barh([2, 1, 0], values, height=.52, color=[teal, orange, gray])
    ax_a.set_yticks([2, 1, 0], ["Eligible", "Partial labels;\ninsufficient support", "No known\ndense slots"])
    for y, value in zip([2, 1, 0], values):
        ax_a.text(value + .5, y, str(value), va="center", fontsize=12, weight="bold")
    ax_a.set_xlim(0, 24)
    ax_a.set_ylim(-.55, 2.55)
    ax_a.set_xticks([0, 6, 12, 18, 24])
    ax_a.set_xlabel("Stations (48 total)", labelpad=9)
    ax_a.set_title("A  |  Label eligibility", loc="left", fontsize=12, weight="bold", pad=20)

    style(ax_b)
    ax_b.barh([1, 0], [b["baseline_high"]] * 2, height=.48, color=blue)
    ax_b.barh(0, b["categories"]["eligible"], left=b["baseline_high"], height=.48, color=teal)
    ax_b.text(3.5, 1, "7", ha="center", va="center", color="white", weight="bold")
    ax_b.text(3.5, 0, "7", ha="center", va="center", color="white", weight="bold")
    ax_b.text(17.5, 0, "+21 eligible", ha="center", va="center", color="white", fontsize=10)
    ax_b.text(28, .33, "28", va="bottom", ha="right", weight="bold", fontsize=11)
    ax_b.axvline(30, color=red, linestyle=(0, (4, 3)), linewidth=1.6)
    ax_b.text(30, 1.49, "Gate: 30", color=red, ha="center", fontsize=10, weight="bold",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax_b.set_yticks([1, 0], ["Frozen baseline", "Potential\naugmented source"])
    ax_b.set_xlim(0, 35)
    ax_b.set_ylim(-.55, 1.75)
    ax_b.set_xticks([0, 10, 20, 30])
    ax_b.set_xlabel("High stations (≥1,500 m)", labelpad=7)
    ax_b.set_title("B  |  Two high stations short", loc="left", fontsize=12, weight="bold", pad=20)
    notes.axis("off")
    notes.text(0, .9, "Other dense high support criteria pass:", fontsize=9.5, weight="bold", va="top")
    for y, text in [(.6, "Positive sites: 3 → 19  (gate ≥10)"),
                    (.32, "Source zones: 4 → 6  (gate ≥5)"),
                    (.04, "Positive zones: 2 → 4  (gate ≥3)")]:
        notes.text(0, y, text, fontsize=9.3, va="top", color=muted)

    style(ax_c)
    zones = list(b["zones"])
    y = np.arange(len(zones))[::-1]
    planned = [b["zones"][zone]["planned"] for zone in zones]
    eligible = [b["zones"][zone]["eligible"] for zone in zones]
    ax_c.barh(y, planned, color="#E1E6EA", height=.58, label="Planned")
    ax_c.barh(y, eligible, color=teal, height=.58, label="Eligible")
    for row, total, retained in zip(y, planned, eligible):
        ax_c.text(total + .45, row, f"{retained}/{total}", va="center", fontsize=10)
    ax_c.set_yticks(y, zones)
    ax_c.set_xlim(0, 24)
    ax_c.set_xticks([0, 5, 10, 15, 20])
    ax_c.set_xlabel("New stations by fixed source zone", labelpad=9)
    ax_c.set_title("C  |  Source zone coverage", loc="left", fontsize=12, weight="bold", pad=20)
    ax_c.text(1, 1.025, "Eligible / planned", transform=ax_c.transAxes, ha="right", fontsize=9, color=muted)
    ax_c.legend(loc="upper left", bbox_to_anchor=(-.01, -.20), ncol=2, frameon=False, fontsize=9,
        borderaxespad=0, handlelength=1.3, columnspacing=1.5)

    fig.text(.035, .125,
        "All 48 archives were retrieved and decoded. Zero known dense slots are unknown, not evidence of fog absence.",
        fontsize=9, color=muted)
    fig.text(.035, .076,
        "Eligibility: ≥70% known dense slots, ≥10 supported months, and ≥30 known sparse slots. Potential counts assume usable weather for every eligible addition.",
        fontsize=9, color=muted)
    fig.text(.035, .030,
        "The preweather ceiling is 28 high stations versus the locked gate of 30. No new weather, source fits, or 2025 performance estimates were produced.",
        fontsize=9.5, weight="bold", color=ink)
    prefix = pathlib.Path(out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".svg"):
        fig.savefig(prefix.with_suffix(suffix), dpi=190, facecolor="white",
            metadata={"Creator": "Kiri V0.40 source support audit", "Date": None})
    plt.close(fig)
    print(json.dumps(b, indent=2, allow_nan=False))
    return b


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True)
    parser.add_argument("--screen", required=True)
    parser.add_argument("--out-prefix", default="docs/figures/ML_V0_40_source_support")
    args = parser.parse_args()
    plot(args.reference, args.screen, args.out_prefix)
