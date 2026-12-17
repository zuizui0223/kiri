# Spatial prediction of daytime low-liquid detection frequency

[Protocol](WIND_FREQUENCY.md) · [Model run](https://github.com/zuizui0223/kiri/actions/runs/49967915818) · [Repeatability](https://github.com/zuizui0223/kiri/actions/runs/49968267887) · [Numbers](evidence/wind_frequency.json)

Do not adopt the 10 km feature. Small average site MAE gain in panel 1 reverses in panel 0. In 7 of 8 box-panel comparisons, adding upwind relief reduced the ability to rank matched sites. The previously replicated two-day assignment among switches does not transfer to this spatial prediction task.

Each fit holds out one of four Appalachian boxes and one complete 36-day panel at 18 UTC. Panel 1 uses 2024 days 3/21/27 and panel 0 uses 2023 days 5/19 plus 2024 day 12 each month. All region means below give each box equal weight. Frequency uses 30+ good binary masks, low liquid with valid top 0–3000 m ASL as detected, all other retained masks as undetected. Obscuration and retrieval quality affect the target. No cloud base, surface contact, annual fog, or 90 m validation.

| Test | Model | MAE pp | Mean site Spearman | Cell-centered MAE pp | Cell-centered Spearman | Pair accuracy % | Daily Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | logit | 5.562 | 0.048 | 2.964 | 0.216 | 50.22 | 0.1159 |
| 1 | base | 4.439 | 0.222 | 2.884 | 0.215 | 51.33 | 0.1182 |
| 1 | wind | 4.373 | 0.256 | 2.908 | 0.205 | 49.59 | 0.1198 |
| 0 | logit | 7.315 | 0.047 | 2.859 | 0.251 | 51.93 | 0.1369 |
| 0 | base | 6.277 | 0.052 | 2.839 | 0.246 | 51.76 | 0.1324 |
| 0 | wind | 6.356 | 0.054 | 2.888 | 0.227 | 50.42 | 0.1342 |

24,024 pixels per panel. Pair accuracy is averaged within then across cells using full calendars and unequal frequencies within 50 m elevation (286,410 primary, 282,686 reverse). Reused pixels and dates do not constitute independent trials. No significance claim. Centering subtracts respective cell means for diagnostic evaluation only.

Logit uses all features. Base MLP uses ERA5 weather, patch elevation and elevation relative to cell mean. Wind MLP adds 10 km wind-aligned rise set to zero in winds below 2 m/s. Both use 90,000 sampled pixel-days per fit, two seeds, same 32/16 hidden units, same inputs except zeroed final column for base. Models optimize daily classification, then average probabilities over valid dates. These are comparisons with fitted baselines, not with the production MCI.

## Observation repeatability

On the same pixels observed on all 72 dates, compare panel frequencies directly. Matched pairs must have unequal frequencies in both panels. Means across boxes are 0.040 site Spearman, 0.116 centered Spearman and 51.85% rank agreement. This is a stability diagnostic under different weather samples, not an upper bound on prediction or a direct estimate of instrument error.

| Box latitude N | Pixels | Site rho | Centered rho | Matched pairs | Agreement % | Wind minus base MAE pp, panel 1 | Panel 0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 34–36 | 7000 | 0.094 | 0.276 | 82093 | 53.39 | 0.024 | -0.155 |
| 37–39 | 6361 | 0.118 | 0.106 | 47461 | 51.31 | -0.040 | 0.450 |
| 40–42 | 5669 | -0.004 | 0.053 | 51948 | 51.60 | -0.065 | -0.029 |
| 43–45 | 4994 | -0.048 | 0.028 | 29123 | 51.09 | -0.182 | 0.047 |

Evidence JSON repeatability per-panel tuples are [cell count, cell-balanced MAE difference, lower and upper exploratory bootstrap limits, fraction of cells improved]. Cell resampling ignores spatial correlation and shared dates. The table uses pixel-balanced MAE within each box. Future work should measure split-panel stability over longer archives before interpreting persistent within-cell differences.
