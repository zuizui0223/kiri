# Upwind relief and cloud side in the Appalachians

[Design](WIND_PATH.md) · [First run](https://github.com/zuizui0223/kiri/actions/runs/49948032352) · [Sensitivity run](https://github.com/zuizui0223/kiri/actions/runs/49948271253) · [Metrics](evidence/wind_path.json)

The samples reproduce [the previous reversal comparison](WIND_FLIP_RESULTS.md). Two fixed GOES pixels in one ERA5 cell, patch elevations within 50 m, both wind speeds ≥2 m/s, turn ≥135°, one low liquid mask and one clear on each date. Of 25,598 comparisons, 12,323 switched (10,657 pixel pairs, 144 cells, 67 date pairs from 29 days). Raw counts and balanced rates have different denominators.

**Predicting a switch.** When the larger 10 km rise moved to the other pixel, cloud switched in 47.13% of 11,177 comparisons. When it stayed, cloud switched in 48.79% of 12,450. These are raw descriptive proportions excluding tied rises on either day. There is no positive separation here.

**Primary analysis.** On known switches the mean of two per-day side scores was 57.15% (48.51–65.78%), versus 44.76% downwind and 48.98% perpendicular. Upwind minus downwind +12.39 pp (−5.79 to +30.56). Across all reversed comparisons the upwind score was 53.14% (45.24–61.03%). Count ties as half. Averaging is first within cell and date pair, then across cells within each date pair, finally across date pairs. Approximate intervals use delete-one-date jackknife, conditional on the study area.

**Exploratory ordering.** Given that cloud switched, assign the two observed cloudy sides to dates by comparing the signed terrain contrast (rise at A minus rise at B) on date 1 versus date 2. Assign A to the date with larger contrast. This cancels any fixed additive site difference in the score. It requires knowledge of the switch and both wind fields. Treat distance comparisons and all ordering diagnostics as exploratory with unadjusted intervals.

| Reach km | Per-day % | Ordering % (95%) | Downwind order % | Crosswind order % | Order advantage vs crosswind pp (95%) |
|---|---:|---:|---:|---:|---:|
| 2 | 52.32 | 55.21 (43.87 to 66.55) | 45.98 | 50.93 | 4.27 (-8.22 to 16.76) |
| 5 | 56.50 | 60.69 (51.05 to 70.32) | 42.40 | 51.60 | 9.09 (-0.02 to 18.20) |
| 10 | 57.15 | 62.12 (51.12 to 73.11) | 46.20 | 50.00 | 12.12 (0.09 to 24.15) |
| 20 | 52.77 | 55.82 (44.39 to 67.24) | 50.05 | 50.24 | 5.58 (-7.16 to 18.31) |

At 10 km, omitting each date gives 58.53–64.69%, omitting each box gives 60.29–64.02%. Within-year subsets score 59.60% (2023) and 62.24% (2024). Raw comparison weighting gives 55.39%, equal pixel pairs 54.57%, equal cells 58.34%. Effect size is sensitive to the target population. The contrast with downwind ordering is +15.92 pp (−6.99 to +38.82). The crosswind interval barely clears zero before multiplicity adjustment. Validate 10 km on new dates before use.

**Moisture threshold.** Using the [approximate lifting condensation level](https://web.ics.purdue.edu/~dchavas/teaching/interactive/cloud-formation.html) with target-cell surface air gives distinct excess scores on only 0.36% of weighted switched pair-days at 10 km. Neither day-pair ordering nor moisture effects can be reliably tested with that threshold. Terrain rise is a geometric proxy, not measured parcel ascent. Wind is held straight at its endpoint value, sampled terrain minima can cross intervening ridges, and there is no upstream parcel humidity. Satellite cloud top is coarser than the mask and parallax remains. These are separated daytime snapshots, not tracking a moving cloud or testing ground immersion.

JSON triples give estimate and approximate lower/upper bounds. For ordering only, acc, down and cross refer to assignments, gain is up minus down and order is up minus cross. In other blocks order is the fraction with positive summed cloudy-minus-clear rise differences (ties half), interpretable as date assignment only on switches. Predict fields give unweighted count and switch fraction. No changes to MCI.
