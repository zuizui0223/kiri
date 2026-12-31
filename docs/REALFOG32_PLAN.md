# RF32 — observation-period transfer of the frozen RF31b contact gate

Status: **started, not a release** (2026-12-31 JST). [Actions run 52884913469](https://github.com/zuizui0223/kiri/actions/runs/52884913469).

## Fixed evidence and scope

- Official RealFog Japan v1.2 is read-only. Both release archives are checksum-checked; all 344,609 mountain pixels are checked, including the 1,789 already-corrected pixels. The two new sites are method 1 and outside the protected camera neighbourhoods. No raster is edited.
- RF31b contact switch is frozen; ridge experts reproduce the previous external aggregate predictions to within 2e-8 without using either external observation as a target. Its earlier choice was exploratory, not a new independent selection.
- Independent source A: [Tanzawa Oyama thesis, section 2.3.1](https://waseda.repo.nii.ac.jp/record/2002460/files/Honbun-9522.pdf), annual mean fog visibility fraction 30% (2009–2019) and 35% (2019). Observation height 1252 m.
- Independent source B: [Akagi, Umeda et al., table 1](https://www.pref.gunma.jp/uploaded/attachment/44894.pdf), 2009–2016 fog sensor total recorded hours and annual survey dates. Height 1500 m. Pooled observed fraction 14.3433%. Sensor response is not assumed identical to a visibility threshold. Exact interruption times unavailable.

## Matched predictions

The schedule uses two distinct calendar dates (or one when only one date exists) in each month of each observation year and each 3-hour JST bin. Akagi dates are confined to the actual deployment windows and weighted by annual operating hours, with unknown downtime distributed uniformly. Oyama annual estimates are equally weighted by year, with month lengths accounted for. There are 3152 site-timestamps, 2319 unique UTC timestamps. ERA5 hourly archive, 16 original surface and vertical variables, 14 pressure levels, bilinear interpolation at the containing 500 m pixel, original frozen stage-three ensemble and national elevation ramp. The nearest ERA5 column and 25 m height bins for cloud-relative features match RF31. Frozen native DEM geometry is reused.

Comparison on identical sampled weather and exposures:
1. Period-coarse: unchanged national core and 500 m pixel height; a period-specific analogue of the unchanged method-1 cell, not the published normal.
2. Native-direct: same model and coarse terrain context, with the actual observation height.
3. Coarse elevation ridge.
4. Native DEM subgrid elevation ridge (height, height difference, within-pixel SD).
5. Cloud-only ridge (cloud contact, distance to base and top).
6. Conditional mixture of 4 and 5, weighted by contact conditional on cloud occurrence.
7. Same mixture applied only 9/12/15 JST, May–October.

Use the original ridge weights (equal region, camera), shrinkage alpha=4, standardization on training only, standardized clipping ±3 and logit shift clipping ±0.5; preserve all fixed holdout mountains and 75 km exclusion. Cloud layer thresholds: cloud fraction >=0.2 and cloud liquid water >=1e-5. Coefficients fixed before ERA5 evaluation; no target-year or target-site fitting. Expert shifts and gate are computed for pooled season/hour groups then applied to yearly season/hour coarse probabilities. All-hour and cold-season applications transfer daylight warm-season coefficients, so aggregate validation alone cannot establish accuracy separately by hour/season. Report two deterministic draw sensitivities; samples are not all hourly observations. Published v1.2 normal is a separate unmatched reference.

## Prespecified outputs

- `primary_scores.csv`: Oyama 2009–2019 and Akagi 2009–2016 pooled actual-period absolute error (percentage points). 
- `period_matched_scores.csv`: additionally Oyama 2019, each Akagi year, and draw sensitivities.
- `akagi_annual_error.csv`: unweighted yearly MAE/RMSE/bias.
- `site_season_hour_features_and_gate.csv`: diagnostic seasonal/diurnal switching, not independent per-hour validation.
- Require complete paired sample support and report whether the fixed switch beats both period-coarse and subgrid-only in both sites. No release adoption from these two aggregate benchmarks alone.
