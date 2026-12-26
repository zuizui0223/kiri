# Preserving fog ranks during frequency calibration

[Actions](https://github.com/zuizui0223/kiri/actions/runs/51923441655) reuses paired forecasts from runs 51517243117 and 51519423091. No observation labels enter the multiplier. This is exploratory reuse of 2021 and 2024, two daily hours and 112 sites. Network means east China or mainland Southeast Asia separately within each year. Regional means the four pre-existing quadrants within each network.

Multiply each horizontal probability by the ratio of the equal-station mean contrast frequency to the equal-station mean horizontal frequency. All factors here are below one. The script rejects out-of-range probabilities. This preserves within-station ordering and quadrant station rankings. A shared network multiplier also preserves pooled AP within the network-year by construction. It changes absolute thresholds. Quadrant scaling changes cross-quadrant ordering and reduces Southeast Asia pooled AP to .03346 and .02583.

|Panel|Year|Network multiplier|Station MAE pp before → after|Predicted vs observed station mean % after|
|---|---|---:|---:|---:|
|China|2021|.4357|1.831 → 1.182|.967 vs 1.582|
|China|2024|.3581|1.711 → 1.183|.746 vs 1.597|
|Mekong|2021|.2005|2.087 → .665|.507 vs .460|
|Mekong|2024|.1982|2.107 → .635|.489 vs .455|

Use refit_mae_pp for the paired MAE difference with the multiplier recomputed in each of 2,000 quadrant-stratified station resamples. Other intervals condition on the original predictions. All leave-one-site-out sensitivity estimates recompute the multiplier. MAE reduction persists in every deletion. China underestimation remains. This method cannot improve the relative ranking of sites and requires a defined network and period. No global or prospective adoption.
