# Low liquid detections across two years

[Plan](CLOUD_CALENDAR.md) · [Acquisition](https://github.com/zuizui0223/kiri/actions/runs/49987258308) · [Repeatability](https://github.com/zuizui0223/kiri/actions/runs/49987611315) · [Evidence](evidence/cloud_stability.json)

356 daytime dates at 18 UTC, 179 from 2023 and 177 from 2024. Missing scans on 2023-09-11, 2024-09-09, 2024-09-28, 2024-11-15. All 24,024 good binary pixels retained. 2023-06-01 required a coordinate check, maximum matched offset 0.31 m. Includes the earlier 72 dates. Same GOES mask, phase and low-top criteria as WIND_FREQUENCY. Non-detection includes obscuration and unavailable phase or height. This is not surface fog. No weather adjustment.

Within each year sample the same number of dates per month without replacement, 40 draws. Full uses all dates, equally weighted months. Mixed draws use two disjoint, equal-length sets each balanced across 24 year-months, not held-out years. Report mean box Spearman across pixels, approximate 5/10/25/50 km bin averages, and pixel anomalies after subtracting ERA5 cell means. Rank is percent agreement of same-cell pixel pairs within 50 m elevation excluding ties in either sample, averaged by cell then box. MAE is intersample mean absolute frequency difference in percentage points. All four boxes receive equal weight.

| Days per set | Pixel | 5 km | 10 km | 25 km | 50 km | Within cell | Rank % | MAE pp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 0.044 | 0.050 | 0.054 | 0.051 | 0.069 | 0.041 | 51.191 | 11.038 |
| 36 | 0.125 | 0.141 | 0.148 | 0.142 | 0.157 | 0.105 | 52.400 | 6.680 |
| 72 | 0.212 | 0.237 | 0.252 | 0.264 | 0.268 | 0.171 | 53.374 | 4.662 |
| 120 | 0.294 | 0.323 | 0.343 | 0.360 | 0.361 | 0.243 | 54.787 | 3.583 |
| 156 | 0.344 | 0.375 | 0.396 | 0.413 | 0.414 | 0.289 | 55.893 | 3.225 |
| full | 0.367 | 0.398 | 0.420 | 0.437 | 0.420 | 0.311 | 55.536 | 3.082 |
| mixed24 | 0.087 | 0.100 | 0.105 | 0.106 | 0.118 | 0.074 | 51.507 | 7.830 |
| mixed72 | 0.217 | 0.243 | 0.261 | 0.265 | 0.260 | 0.174 | 53.249 | 4.533 |
| mixed144 | 0.312 | 0.341 | 0.359 | 0.362 | 0.347 | 0.277 | 55.380 | 3.229 |

Full comparisons included 362,352 matched pairs with repeated pixels. Box correlations south to north were 0.600, 0.396, 0.219 and 0.252. Longer samples improve repeatability, with little separation between 10 and 25 km. This does not identify the true effective resolution. Neither date selections nor pairs are independent replications. JSON arrays contain mean, 2.5 and 97.5 percentiles over selections, then box-specific means from south to north (pair counts summed for total). Quantiles reflect date sensitivity only. 

## Direct spatial regression

[Fit and predictions](https://github.com/zuizui0223/kiri/actions/runs/49987954912) · [Fold metrics](evidence/cloud_spatial_mlp.json)

Exploratory after inspecting repeatability. Hold out both the target year and the target box. Train on the opposite year in three other boxes. Response is the observed frequency in percentage points minus its cell mean. Center predictions within each test cell without using test labels. Zero implies no variation inside a cell (correlation undefined, stored as 0). Height uses mean patch elevation and its cell deviation. Terrain adds cell-centered relief statistics and a 5 by 5 grid of relative heights from the 2 km patch. Ridge alpha 100, MLP 32/16 hidden units, three seeds, up to 25 iterations. No time-varying wind inputs here.

| Year | Model | MAE pp | RMSE pp | Spearman | Pair % |
|---|---|---:|---:|---:|---:|
| 2023 | zero | 1.5755 | 2.0367 | NA | 50.00 |
| 2023 | height | 1.4275 | 1.8160 | 0.402 | 52.97 |
| 2023 | height_mlp | 1.4318 | 1.8237 | 0.398 | 52.97 |
| 2023 | terrain | 1.4171 | 1.7994 | 0.412 | 54.00 |
| 2023 | terrain_mlp | 1.4237 | 1.8084 | 0.402 | 53.62 |
| 2024 | zero | 1.6124 | 2.0793 | NA | 50.00 |
| 2024 | height | 1.4667 | 1.8705 | 0.370 | 52.69 |
| 2024 | height_mlp | 1.4667 | 1.8706 | 0.367 | 52.69 |
| 2024 | terrain | 1.4506 | 1.8471 | 0.389 | 54.43 |
| 2024 | terrain_mlp | 1.4509 | 1.8455 | 0.379 | 53.92 |

Pair accuracy uses differing observed frequencies in the test year, ties in predictions count half. JSON order matches the four numerical columns, with pair accuracy a fraction. Terrain ridge had the lowest average MAE in both years. Gains over elevation were small. MLP did not provide a consistent advantage. No test of absolute annual fog levels or product MCI skill, no deployment.
