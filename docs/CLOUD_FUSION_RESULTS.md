# Historical satellite context, pressure-level clouds and multiscale terrain

[Plan](CLOUD_FUSION.md) · [Independent dates](https://github.com/zuizui0223/kiri/actions/runs/50012700588) · [Inputs](https://github.com/zuizui0223/kiri/actions/runs/50012912833) · [CNN](https://github.com/zuizui0223/kiri/actions/runs/50013098680) · [Linear](https://github.com/zuizui0223/kiri/actions/runs/50013201971) · [Paired audit](https://github.com/zuizui0223/kiri/actions/runs/50013485897) · [Numbers](evidence/cloud_fusion.json)

The full CNN was not the best annual predictor. Multiscale terrain improved point estimates over local terrain alone. The CNN gain from the 2022 satellite map varied by fold. Removing the pressure-level cloud terms slightly lowered annual MAE but raised daily RMSE. Keep the existing MCI unchanged.

## Data and validation

164 historical 18 UTC GOES dates in 2022 (13 or 14 per month), with 24,024 complete pixels. A 2022 month-balanced frequency map provides 5×5 native-grid neighborhoods at one and two pixel steps. Extract means and deviations excluding the center pixel, replacing center and missing edges by the neighborhood mean. No 2023–24 satellite dates enter predictor construction. Historical satellite coverage in the test region is required. No contemporaneous neighboring cloud observations. This estimates recurring spatial structure.

Use the 356 daytime labels in 2023–24 (CLOUD_STABILITY_RESULTS). Hold out both one year and one of four Appalachian boxes. Same target as CLOUD_AIR_RESULTS, namely within-cell deviations in low-liquid detection, not ground contact. Weight months equally. Fit on three other boxes in the opposite year. No future forecasting claim.

Four 5×5 DEM channels sample approximately 2/5/10/20 km wide squares relative to local mean height. Larger grids average five DEM samples per node. Concatenate the four satellite channels. Shared 3×3 valid convolution with eight filters implemented as unfolded patches and a shared linear layer, ReLU, then local terrain covariates and 32/16 hidden units. Three seeds per fit, 20 epochs, 16 response coefficients. Condition the outputs on wind and surface moisture and multiply six coefficients by actual 925/850/700 hPa RH and cloud fraction, masking underground levels. Both daily and annual squared errors are optimized. Matched ridge uses identical standardized pixels and covariates with penalty 100, without convolution. Per-cell centering uses predictions only at evaluation.

## Equal fold means

| Model | MAE 2023 | MAE 2024 | MAE | RMSE | Spearman | Pair % | Daily RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| full | 1.38143 | 1.42782 | 1.40462 | 1.77607 | 0.40980 | 55.30717 | 21.19530 |
| no_sat | 1.38829 | 1.42767 | 1.40798 | 1.78627 | 0.40712 | 55.45560 | 21.19639 |
| no_cloud | 1.37866 | 1.42405 | 1.40135 | 1.77264 | 0.41229 | 55.54065 | 21.19684 |
| no_vertical | 1.37995 | 1.42333 | 1.40164 | 1.77188 | 0.41204 | 55.68756 | 21.20032 |
| local | 1.39950 | 1.43353 | 1.41651 | 1.79181 | 0.39871 | 54.23809 | 21.19748 |
| no_dem | 1.54124 | 1.58277 | 1.56200 | 2.00034 | 0.17739 | 52.58174 | 21.22770 |
| simple | 1.40237 | 1.43834 | 1.42036 | 1.80159 | 0.39708 | 54.06904 | 21.20248 |
| linear | 1.37611 | 1.41965 | 1.39788 | 1.77017 | 0.41927 | 55.97298 | 21.19906 |
| linear_no_sat | 1.38852 | 1.42337 | 1.40595 | 1.78531 | 0.41152 | 55.58061 | 21.19852 |

Errors are percentage points. Pair accuracy uses same-cell sites within 50 m elevation, excluding ties in observed frequency. Evidence vectors list MAE, RMSE, Spearman, pair fraction, daily RMSE and daily MSE reduction versus zero. Local retains 2 km terrain and all other inputs. Simple retains only local terrain and surface weather. No_cloud removes upper cloud alone. No_vertical removes upper RH as well. No_dem removes all terrain. No_sat excludes historical maps.

## Paired annual error changes

Positive means lower MAE with the full CNN. Resample 1° blocks inside each box 5,000 times, keeping years together. These conditional percentile intervals omit uncertainty from training, temporal sampling and transfer to new mountain systems. Only 16 blocks and two years. Folds overlap and tests are exploratory.

| Reference | MAE reduction pp | 2.5% | 97.5% | Folds won | Blocks won | Cells won |
|---|---:|---:|---:|---:|---:|---:|
| no_sat | 0.003354 | -0.005599 | 0.014048 | 4/8 | 6/16 | 164/324 |
| local | 0.011891 | 0.006180 | 0.017712 | 6/8 | 12/16 | 199/324 |
| no_cloud | -0.003270 | -0.005382 | -0.001199 | 1/8 | 5/16 | 149/324 |
| no_vertical | -0.002986 | -0.006385 | 0.000659 | 2/8 | 3/16 | 157/324 |
| no_dem | 0.157377 | 0.096259 | 0.229523 | 8/8 | 16/16 | 243/324 |
| simple | 0.015734 | 0.005300 | 0.027123 | 5/8 | 9/16 | 177/324 |
| linear | -0.006746 | -0.012806 | 0.000008 | 3/8 | 6/16 | 137/324 |
| linear_no_sat | 0.001322 | -0.008074 | 0.012408 | 3/8 | 7/16 | 151/324 |

Atmospheric inputs are reanalysis contemporaneous with target observations. High cloud obscuration, coarse cloud-top retrieval and uncorrected parallax affect detection. No test of night, 90 m, predictive fog frequency or a 1991–2020 hindcast. 2022 imagery must not be treated as historical observations of prior decades.
