# MCI v1 pilot — results (uncalibrated raw ERA5 frequency)

Runs:
- 49179663232: probe, columns and accumulation for 2011–2020, 12 months × 320 sampled hours each, all succeeded.
- 49181374204: re-render and quicklooks, published to branch `results/mci-pilot`.

## ERA5 access (probe)
- ARCO model-level geopotential and `fraction_of_cloud_cover` are chunked (1 time, 18 levels, full globe), Blosc lz4. Surface `total_precipitation` is chunked (1, full globe).
- 1991–2020 coverage is present.
- Reading levels 88–137 (z ≈ 8.3 km down to ~10 m above model ground) plus precipitation takes **1.5–1.9 s per hour**. One month × 10 years (320 h) takes 8.5–10 min per job.
- Full 1991–2020 at 4 days × 8 h per month is 11,520 h, about 5–6 h of reading in total. Daily 3-hourly sampling (87,660 h) is also affordable.

## Pilot tiles: annual CIF by 250 m elevation band (mean over land pixels)
| Tile | Peak band | Peak CIF | Notes |
|---|---|---|---|
| Tenerife N28W017 | 1000–1250 m | .062 (NE .08 vs SW .04) | Ring at the laurel-belt elevation; strongest on Anaga and the north ridge; decline above 1500 m |
| Maui N20W157 | 1500–1750 m | .109 | Inversion: falls to .041 at 2500 m. Daytime maximum in the belt. **Weak windward/leeward contrast** |
| Monteverde N10W085 | 750–1250 m | .185 | Night > day below 1500 m |
| Säntis/Alps N47E009 | 2500 m | .183 | Increasing with elevation |
| Taiwan N23E120 | 2000–2250 m | .171 | Day > night on high ridges, night > day mid-slope |
| Kilimanjaro S04E037 | 3000–3750 m | .143 | Day maximum at 3500 m (.197), decline above 4000 m |
| Yakushima N30E130 | 1500 m | .147 | DJF .282 |
| Sado N38E138 | 500–750 m | .034 | Low ridge |

## Assessment
1. Vertical structure is physically plausible everywhere: a belt peaks then declines above the inversion, and day versus night differs by elevation.
2. **Absolute frequencies are too low for cloud forests.** Raw grid-mean cloud fraction gives .15–.19 where in-situ studies report far higher immersion. For example, Luquillo above 900 m: about 80% of night hours and 49% of day hours (time-lapse, 2014–2016). Calibration is mandatory.
3. **Sub-grid windward/leeward contrast is weak.** At 0.25° only between-column differences appear; Haleakalā is nearly symmetric.

## Next
- **Phase C calibration.**
  - Targets: hourly mountain-station in-cloud labels, 1991–2020 ISD; published immersion series (Luquillo etc.) as independent checks.
  - Sub-grid exposure term: ERA5 wind at cloud level × slope normal, plus height above model ground.
  - MODIS daytime cloud frequency as a candidate fine-scale constraint, kept out of the validation folds.
- **Global terrain index:** per-column DSM range from all GLO-90 tiles.
- **Full 1991–2020 accumulation**, then uint8 global COG release.
