# MCI v1 map pilot — uncalibrated ERA5 CF proxy

**実行完了後の結果： [MCI_PHASE_C_RESULTS.md](MCI_PHASE_C_RESULTS.md)**


This records the original 2011–2020 eight-tile pilot. It establishes an executable retrieval-to-map path, not accuracy of absolute local cloud-immersion frequencies. The interpretation and resource estimates below were corrected during Phase C review; the original numerical summaries are preserved as historical pilot outputs.

Runs:

- [49179663232](https://github.com/zuizui0223/kiri/actions/runs/49179663232): probe, columns and accumulation, 12 months × 320 sampled times, workflow jobs succeeded.
- [49181374204](https://github.com/zuizui0223/kiri/actions/runs/49181374204): re-render and quicklooks on branch `results/mci-pilot`.

## Access measurements and scope

The original model-level geopotential and cloud-fraction read, plus surface precipitation, took **1.5–1.9 seconds per sampled time** in that runner. The arrays use global horizontal chunks, so this is not a per-station retrieval estimate. The addition of both wind components changes the workload and requires a separate measurement.

| Requested time sample, 1991–2020 | Number of times | Sequential read-only extrapolation at 1.5–1.9 s |
|---|---:|---:|
| Four days/month, eight times/day | 11,520 | 4.8–6.1 h |
| Every day, eight times/day | 87,664 | 36.5–46.3 h |
| Every hour | 262,992 | 109.6–138.8 h |

These are arithmetic extrapolations, excluding global DEM indexing, vertical interpolation at all supported columns/heights, winds, retries, tile rendering, storage and transfer. They do not establish a globally complete product in a few hours.

The original time-axis check was insufficient to prove valid content throughout 1991–2020. Phase C adds actual finite profile/precipitation reads at the start and end of every year. Even that remains a sampled probe at selected columns; full requested coverage must be checked during accumulation.

## Original annual raw-CF summaries by 250 m elevation band

| Tile | Peak band | Peak raw CF | Original diagnostic observation |
|---|---|---|---|
| Tenerife N28W017 | 1000–1250 m | .062 (NE .08; SW .04) | Band near the expected laurel-forest elevation; strongest on Anaga/north ridge |
| Maui N20W157 | 1500–1750 m | .109 | Declines to .041 at 2500 m; windward/leeward contrast is weak |
| Monteverde N10W085 | 750–1250 m | .185 | Original diagnostic: night exceeds day below 1500 m |
| Säntis/Alps N47E009 | 2500 m | .183 | Increasing within the available terrain elevation range |
| Taiwan N23E120 | 2000–2250 m | .171 | Original diagnostic: day exceeds night on high ridges, reverse at mid-slope |
| Kilimanjaro S04E037 | 3000–3750 m | .143 | Original daytime maximum near 3500 m; decrease above 4000 m |
| Yakushima N30E130 | 1500 m | .147 | DJF .282 |
| Sado N38E138 | 500–750 m | .034 | Low ridge |

The day/night aggregation has since been corrected to weight each month's day/night duration. The original day/night diagnostics above should not be treated as final numbers until regenerated with that correction. Phase C includes a real Alps-tile regression render using the saved accumulators and exposes all 24 monthly day/night layers.

## What the pilot does and does not show

The elevation patterns motivate further testing, and the weak Maui aspect contrast identifies a limitation in the current coarse-atmosphere interpolation. Visual resemblance to expected vegetation belts does not quantify independent predictive accuracy.

The [Luquillo time-lapse study](https://www.usgs.gov/publications/a-method-quantifying-cloud-immersion-a-tropical-mountain-forest-using-time-lapse) reported about 80% night-time and 49% daytime immersion above 900 m for its particular sites and 2014–2016 observations. Those values are not paired with the eight pilot tiles, sampling dates or local heights. They show why a point-level target matters; they do **not** establish a universal multiplicative underestimate or a global correction factor. Grid-box CF and point immersion have different support, and the discrepancy may also depend on model physics, height reference, observation definition and temporal sampling.

No EarthEnv/CHELSA superiority, 90 m effective resolution, fog-water volume, or cloud-base-height trend has been established.

## Phase C

The implemented observation audit and fixed regional-transfer protocol are in [MCI_PHASE_C.md](MCI_PHASE_C.md). The global accumulation/release decision remains conditional on real validation, adequate label support and a measured resource plan. A successful workflow is evidence of computation, not a substitute for those conditions.
