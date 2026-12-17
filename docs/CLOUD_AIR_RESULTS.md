# Continuous weather and pressure-level cloud responses

[Plan](CLOUD_AIR.md) · [Pressure fields](https://github.com/zuizui0223/kiri/actions/runs/50003590277) · [Model and held-out predictions](https://github.com/zuizui0223/kiri/actions/runs/50004118364) · [Metrics](evidence/cloud_air.json)

Same 356 GOES dates, 24,024 pixels and four Appalachian boxes as CLOUD_REGIME_RESULTS. Each test holds out both a year and a region. Fields at 18 UTC from ERA5 ARCO, matched by date and cell to the existing surface winds. Relative humidity over water uses Kiri's profile_features function with specific humidity, pressure and temperature. At 925, 850 and 700 hPa, exclude pressure at or above the grid's surface pressure, setting the corresponding effect to zero. These pressure levels do not follow local terrain.

Terrain maps to coefficients through a 32/16 ReLU MLP (three seeds, 24 epochs) or a regularized linear map with alpha 100. Each model blends two responses per wind class (four directions and weak flow) using either a 3 K dewpoint-depression threshold or exp(−max(T−Td,0)/4 K). Additional terrain coefficients multiply RH minus 0.65 and/or ERA5 cloud fraction at each level. The scaling and offsets are exploratory choices. No time-of-day or season input. Fit monthly balanced daily and annual squared errors with equal objective weights. Quadratic loss checked against direct evaluation. Predictions and observations are centered within each ERA5 cell. The test year’s observed weather is available, so this is a retrospective reconstruction.

| Model | MAE 2023 | MAE 2024 | MAE pooled folds | Annual RMSE | Spearman | Pair % | Daily RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| ridge_binary | 1.40001 | 1.43730 | 1.41866 | 1.80022 | 0.40022 | 54.30870 | 21.20259 |
| mlp_binary | 1.40661 | 1.44036 | 1.42348 | 1.80604 | 0.39443 | 53.96795 | 21.20311 |
| ridge_continuous | 1.39750 | 1.43595 | 1.41672 | 1.79729 | 0.40034 | 54.32071 | 21.20243 |
| mlp_continuous | 1.40381 | 1.43755 | 1.42068 | 1.80198 | 0.39471 | 54.03156 | 21.20292 |
| ridge_rh | 1.39897 | 1.43790 | 1.41843 | 1.80019 | 0.40060 | 54.33506 | 21.19982 |
| mlp_rh | 1.40785 | 1.43996 | 1.42391 | 1.80693 | 0.39390 | 53.93632 | 21.20012 |
| ridge_cloud | 1.39737 | 1.43449 | 1.41593 | 1.79609 | 0.40022 | 54.32792 | 21.20292 |
| mlp_cloud | 1.40598 | 1.43974 | 1.42286 | 1.80500 | 0.39386 | 53.90698 | 21.20379 |
| ridge_both | 1.39839 | 1.43636 | 1.41737 | 1.79875 | 0.40051 | 54.35491 | 21.19840 |
| ridge_shift | 1.39839 | 1.43636 | 1.41737 | 1.79875 | 0.40051 | 54.35491 | 21.20783 |
| mlp_both | 1.40649 | 1.44047 | 1.42348 | 1.80608 | 0.39418 | 53.87473 | 21.19864 |
| mlp_shift | 1.40649 | 1.44047 | 1.42348 | 1.80608 | 0.39418 | 53.87473 | 21.21300 |

MAE and RMSE in percentage points. Equal means over eight folds. Spearman is spatial rank correlation. Pair accuracy compares same-cell pixels within 50 m elevation, omitting observed ties. The final evidence-vector field gives daily squared-error reduction relative to predicting zero cell deviation, in squared points. Shift permutes the three-level humidity and cloud vectors together within month by half the available observations. Mean weather contributions remain identical by construction. Only daily scores are informative for this control.

All 356 dates and 324 cells were aligned. 90.41% of cell-days had usable 925 hPa data, and all had 850/700 hPa. Binary is refitted here under the same objective as the continuous models. Tiny implementation differences from the earlier experiment should not be interpreted as new evidence.

Continuous surface moisture reduced annual MLP MAE by 0.20% versus binary. Adding both vertical inputs raised that error by 0.20% relative to continuous surface. The lowest annual MAE was continuous + cloud ridge, less than 0.001 point ahead of continuous ridge. Correct profile timing lowered joint MLP daily RMSE versus the shift in all eight folds, by 0.01436 point on average. This small temporal effect does not establish improvement in long-term spatial ranking. No deployment.

These samples share years, cells and fitted models. No independent replication or causal attribution. Satellite detections can miss obscured low cloud and do not directly measure ground immersion, night, or 90 m performance. Existing MCI output unchanged.
