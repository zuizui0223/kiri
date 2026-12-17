# Does cloud side switch with wind reversal?

[Protocol](WIND_FLIP.md) · [Run and repeated pairs](https://github.com/zuizui0223/kiri/actions/runs/49947016575) · [Metrics](evidence/wind_flip.json)

No evidence of excess switching with reversal. The primary contrast is −1.29 percentage points, approximate 95% date jackknife interval −13.68 to +11.09. In 7,444 pairs with both types of comparison, the switch fraction was 49.09% for reversed versus 50.38% for stable wind. These are conditional on exactly one cloud at each snapshot. They do not measure individual cloud motion, simultaneous cloud cover, or ground contact.

36 GOES-16 snapshots over four Appalachian boxes in 2023–24. Filtered as in LOW_TERRAIN_RESULTS. Use 10 m ERA5 vector turns in the common cell at 18 UTC. Elevation is mean GLO-90 height over a roughly 2 km patch. Days are separated observations and can differ in season and moisture. Each cell contributes equally within each date pair, then each date pair equally within class. Delete one date with all linked comparisons for jackknife standard errors. Not independent replicates and no adjustment for spatial extrapolation. Common pairs receive equal weight and paired contrasts are descriptive.

| Condition | Reversed % | Stable % | Difference pp | Approx 95% pp | Common pairs | Common reversed % | Common stable % |
|---|---:|---:|---:|---|---:|---:|---:|
| main | 46.20 | 47.49 | -1.29 | -13.68 to 11.09 | 7444 | 49.09 | 50.38 |
| near | 43.20 | 51.83 | -8.64 | -21.56 to 4.28 | 1711 | 47.45 | 50.69 |
| wide | 49.61 | 47.37 | 2.24 | -10.72 to 15.21 | 13153 | 49.75 | 49.98 |
| strict | 47.17 | 46.42 | 0.75 | -13.49 to 14.99 | 5111 | 50.25 | 49.44 |
| light | 45.30 | 47.03 | -1.73 | -11.64 to 8.17 | 16723 | 47.95 | 48.09 |
| shared | 47.25 | 50.27 | -3.01 | -16.60 to 10.58 | 6001 | 48.08 | 50.25 |
| all | 48.71 | 50.91 | -2.20 | -11.72 to 7.32 | 41694 | 49.45 | 48.85 |
| south | 41.46 | 41.80 | -0.34 | -20.63 to 19.95 | 1863 | 53.88 | 51.63 |
| north | 49.61 | 49.28 | 0.33 | -14.01 to 14.67 | 5581 | 47.49 | 49.97 |

Main ≤50 m, ≥2 m/s, ≥135° versus ≤45°. Near ≤10 m, wide ≤100 m, strict ≥150° versus ≤30°, light ≥1 m/s, shared requires low-top context also at clear pixels, all uses all good binary masks, south and north split the boxes. Each sensitivity changes one criterion.