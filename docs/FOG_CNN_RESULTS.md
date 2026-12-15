# Kiri station fog CNN comparison

[Design](FOG_CNN_DESIGN.md) · [Training run](https://github.com/zuizui0223/kiri/actions/runs/49437413673) · [Predictions and metrics](https://github.com/zuizui0223/kiri/actions/runs/49437413673/artifacts/16831062916) · [All metrics](evidence/fog_cnn.json)

## Decision

Keep the current mountain product separate. The joint CNN did not show a clear external Brier improvement over its tabular control. Daytime error fell 6.28% and nighttime error fell 26.78%, but both 95% block intervals crossed zero. Daytime AUC fell while nighttime AUC rose. At night on reserved regional blocks, joint AUC rose from 0.9121 to 0.9202 and the Brier improvement interval was positive. Geography and year differ together across test panels.

The secondary terrain-only addition reduced outside nighttime Brier by 30.8% (gain 0.005360, interval 0.000055 to 0.014625). Below 1,500 m the reduction was 12.9% (gain 0.001619, interval 0.000015 to 0.004440). The lower limits are near zero and comparisons are unadjusted. Negative reports contributed a drop in summed squared error from 49.336 to 16.891, while positive reports rose from 55.504 to 55.663. This is evidence for lower overprediction on reported negatives in this sample. Terrain alone showed no corresponding gain in regional nighttime Brier. Calibrated proximity retained lower outside Brier and site RMSE in both regimes.

For the joint versus tabular comparison, ≥1,500 m stations contributed 98.3% of net daytime and 84.6% of net nighttime outside squared-error reductions (subgroup gain times subgroup n divided by total gain times total n). All 302 daytime and 304 nighttime high-elevation outside observations were negative. These groups cannot assess discrimination. The same sites may occur across regimes. A new geographically distinct panel with positive high-elevation reports is needed to test detection.

## Coverage and checks

The [input workflow](https://github.com/zuizui0223/kiri/actions/runs/49436382213) checked 81,918 station-time keys across 500 UTC times before exclusions. Terrain was available at 99.109% of sampled pixels across 667 station windows. Training plus calibration retained 11,717/11,863 daytime and 13,086/13,258 nighttime rows after terrain filtering. Regional targets retained all rows. Outside targets retained 6,407/6,582 and 6,024/6,188, preserving all 53 and 62 positive reports. The initial metric audit exposed a precision mismatch. The completed job evaluated in float64 and verified Brier, rank AUC where defined, and counts after reloading the predictions in 20 overlapping groups. Class errors in the JSON are sums of squared errors in negative, positive order.

## Paired comparisons

Each model cell shows AUC / Brier × 1,000. A positive gain favors the joint CNN. NA indicates one observed class. Unseen means a two-degree grid cell excluded from both training and calibration.

| Regime / test / stratum | Fog sites / sites | Fog reports / total | Supported | Tab | Vertical | Terrain | Joint | Previous MLP refit | Calibrated proximity | Tab minus joint Brier × 1,000 [95% interval] |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| day/outside/all | 15 / 99 | 53 / 6407 | yes | 0.8900 / 8.678 | 0.8811 / 8.848 | 0.8539 / 8.098 | 0.8723 / 8.134 | 0.8913 / 8.339 | 0.7632 / 7.989 | 0.545 [-0.212, 1.744] |
| day/outside/ge500 | 6 / 41 | 27 / 2856 | no | 0.8654 / 11.179 | 0.8550 / 11.470 | 0.8253 / 9.918 | 0.8454 / 10.158 | 0.8593 / 10.502 | 0.6704 / 9.313 | 1.021 [-0.574, 3.830] |
| day/outside/ge1500 | 0 / 5 | 0 / 302 | no | NA / 18.719 | NA / 21.221 | NA / 4.486 | NA / 7.360 | NA / 12.288 | NA / 0.035 | 11.359 [-0.003, 35.987] |
| day/outside/lt1500 | 15 / 94 | 53 / 6105 | yes | 0.8959 / 8.182 | 0.8870 / 8.236 | 0.8571 / 8.277 | 0.8764 / 8.172 | 0.8964 / 8.144 | 0.7618 / 8.383 | 0.010 [-0.296, 0.297] |
| day/outside/unseen | 15 / 99 | 53 / 6407 | yes | 0.8900 / 8.678 | 0.8811 / 8.848 | 0.8539 / 8.098 | 0.8723 / 8.134 | 0.8913 / 8.339 | 0.7632 / 7.989 | 0.545 [-0.212, 1.744] |
| day/regional/all | 45 / 192 | 63 / 12985 | yes | 0.9222 / 4.693 | 0.9225 / 4.691 | 0.9198 / 4.698 | 0.9249 / 4.677 | 0.9221 / 4.706 | 0.7599 / 4.790 | 0.016 [-0.023, 0.060] |
| day/regional/ge500 | 0 / 17 | 0 / 1006 | no | NA / 0.076 | NA / 0.063 | NA / 0.102 | NA / 0.084 | NA / 0.067 | NA / 0.028 | -0.008 [-0.022, 0.010] |
| day/regional/ge1500 | 0 / 3 | 0 / 97 | no | NA / 0.046 | NA / 0.049 | NA / 0.042 | NA / 0.038 | NA / 0.043 | NA / 0.021 | 0.008 [0.001, 0.009] |
| day/regional/lt1500 | 45 / 189 | 63 / 12888 | yes | 0.9218 / 4.728 | 0.9222 / 4.726 | 0.9194 / 4.733 | 0.9245 / 4.712 | 0.9217 / 4.741 | 0.7596 / 4.826 | 0.016 [-0.023, 0.059] |
| day/regional/unseen | 45 / 192 | 63 / 12985 | yes | 0.9222 / 4.693 | 0.9225 / 4.691 | 0.9198 / 4.698 | 0.9249 / 4.677 | 0.9221 / 4.706 | 0.7599 / 4.790 | 0.016 [-0.023, 0.060] |
| night/outside/all | 20 / 87 | 62 / 6024 | yes | 0.8280 / 17.404 | 0.8279 / 18.302 | 0.8314 / 12.044 | 0.8438 / 12.743 | 0.8202 / 16.337 | 0.7232 / 10.145 | 4.660 [-0.067, 13.706] |
| night/outside/ge500 | 6 / 37 | 15 / 2689 | no | 0.8531 / 22.319 | 0.8597 / 24.226 | 0.8668 / 10.285 | 0.8679 / 11.772 | 0.8575 / 19.917 | 0.6895 / 6.081 | 10.548 [-0.072, 30.445] |
| night/outside/ge1500 | 0 / 4 | 0 / 304 | no | NA / 109.204 | NA / 105.039 | NA / 33.466 | NA / 31.074 | NA / 90.610 | NA / 0.229 | 78.129 [-0.268, 232.307] |
| night/outside/lt1500 | 20 / 83 | 62 / 5720 | yes | 0.8335 / 12.525 | 0.8333 / 13.693 | 0.8362 / 10.906 | 0.8482 / 11.769 | 0.8267 / 12.390 | 0.7228 / 10.672 | 0.756 [-0.151, 2.260] |
| night/outside/unseen | 20 / 87 | 62 / 6024 | yes | 0.8280 / 17.404 | 0.8279 / 18.302 | 0.8314 / 12.044 | 0.8438 / 12.743 | 0.8202 / 16.337 | 0.7232 / 10.145 | 4.660 [-0.067, 13.706] |
| night/regional/all | 90 / 192 | 144 / 14823 | yes | 0.9121 / 8.977 | 0.9154 / 8.824 | 0.9082 / 8.979 | 0.9202 / 8.810 | 0.9079 / 9.016 | 0.7693 / 9.134 | 0.167 [0.009, 0.346] |
| night/regional/ge500 | 6 / 17 | 9 / 1151 | no | 0.8642 / 7.554 | 0.8624 / 7.566 | 0.8654 / 7.566 | 0.8667 / 7.566 | 0.8600 / 7.607 | 0.7531 / 7.456 | -0.011 [-0.081, 0.034] |
| night/regional/ge1500 | 1 / 3 | 3 / 122 | no | 0.9272 / 23.316 | 0.9384 / 23.136 | 0.9328 / 23.432 | 0.9440 / 23.275 | 0.9328 / 23.568 | 0.8109 / 22.282 | 0.041 [0.000, 0.043] |
| night/regional/lt1500 | 89 / 189 | 141 / 14701 | yes | 0.9153 / 8.858 | 0.9183 / 8.705 | 0.9116 / 8.859 | 0.9234 / 8.690 | 0.9116 / 8.895 | 0.7688 / 9.025 | 0.168 [0.002, 0.342] |
| night/regional/unseen | 90 / 192 | 144 / 14823 | yes | 0.9121 / 8.977 | 0.9154 / 8.824 | 0.9082 / 8.979 | 0.9202 / 8.810 | 0.9079 / 9.016 | 0.7693 / 9.134 | 0.167 [0.009, 0.346] |

## Sampled frequency and conditional errors

Site-level values are in percentage points. AP is average precision. Class-conditional errors use each class count as denominator. These measures depend on the observation calendar and reporting process.

| Panel | Model | AUC | AP | Brier × 1,000 | Site RMSE (pp) | Site-month MAE (pp) | Mean squared error, no report of fog | Mean squared error, fog |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| day/outside/all | tab | 0.8900 | 0.0543 | 8.6784 | 3.1145 | 1.5513 | 0.0012 | 0.9057 |
| day/outside/all | vertical | 0.8811 | 0.0532 | 8.8485 | 3.2846 | 1.5800 | 0.0013 | 0.9144 |
| day/outside/all | terrain | 0.8539 | 0.0617 | 8.0979 | 2.3797 | 1.4650 | 0.0006 | 0.9066 |
| day/outside/all | joint | 0.8723 | 0.0763 | 8.1337 | 2.5072 | 1.4746 | 0.0007 | 0.8947 |
| day/outside/all | mlp | 0.8913 | 0.0609 | 8.3391 | 2.7331 | 1.5008 | 0.0009 | 0.9047 |
| day/outside/all | physics_calibrated | 0.7632 | 0.0580 | 7.9890 | 2.0399 | 1.4423 | 0.0002 | 0.9398 |
| day/outside/lt1500 | tab | 0.8959 | 0.1177 | 8.1817 | 2.0609 | 1.3269 | 0.0003 | 0.9057 |
| day/outside/lt1500 | vertical | 0.8870 | 0.0888 | 8.2364 | 2.0792 | 1.3271 | 0.0003 | 0.9144 |
| day/outside/lt1500 | terrain | 0.8571 | 0.1061 | 8.2766 | 2.1592 | 1.3967 | 0.0004 | 0.9066 |
| day/outside/lt1500 | joint | 0.8764 | 0.1185 | 8.1720 | 2.0749 | 1.3612 | 0.0004 | 0.8947 |
| day/outside/lt1500 | mlp | 0.8964 | 0.1293 | 8.1437 | 2.0010 | 1.3296 | 0.0003 | 0.9047 |
| day/outside/lt1500 | physics_calibrated | 0.7618 | 0.0583 | 8.3825 | 2.0903 | 1.4924 | 0.0002 | 0.9398 |
| day/regional/all | tab | 0.9222 | 0.0582 | 4.6926 | 1.0381 | 0.9008 | 0.0002 | 0.9198 |
| day/regional/all | vertical | 0.9225 | 0.0613 | 4.6909 | 1.0405 | 0.8770 | 0.0002 | 0.9301 |
| day/regional/all | terrain | 0.9198 | 0.0558 | 4.6981 | 1.0212 | 0.9260 | 0.0002 | 0.9204 |
| day/regional/all | joint | 0.9249 | 0.0586 | 4.6767 | 1.0123 | 0.8710 | 0.0002 | 0.9255 |
| day/regional/all | mlp | 0.9221 | 0.0540 | 4.7058 | 1.0379 | 0.9232 | 0.0002 | 0.9190 |
| day/regional/all | physics_calibrated | 0.7599 | 0.0320 | 4.7902 | 1.1281 | 1.1481 | 0.0002 | 0.9366 |
| day/regional/lt1500 | tab | 0.9218 | 0.0582 | 4.7275 | 1.0461 | 0.9072 | 0.0002 | 0.9198 |
| day/regional/lt1500 | vertical | 0.9222 | 0.0613 | 4.7258 | 1.0485 | 0.8833 | 0.0002 | 0.9301 |
| day/regional/lt1500 | terrain | 0.9194 | 0.0558 | 4.7332 | 1.0289 | 0.9327 | 0.0002 | 0.9204 |
| day/regional/lt1500 | joint | 0.9245 | 0.0586 | 4.7116 | 1.0201 | 0.8773 | 0.0002 | 0.9255 |
| day/regional/lt1500 | mlp | 0.9217 | 0.0540 | 4.7409 | 1.0459 | 0.9299 | 0.0003 | 0.9190 |
| day/regional/lt1500 | physics_calibrated | 0.7596 | 0.0320 | 4.8261 | 1.1355 | 1.1543 | 0.0002 | 0.9366 |
| night/outside/all | tab | 0.8280 | 0.0459 | 17.4037 | 7.0021 | 2.9622 | 0.0083 | 0.8952 |
| night/outside/all | vertical | 0.8279 | 0.0416 | 18.3023 | 7.2344 | 3.1028 | 0.0093 | 0.8817 |
| night/outside/all | terrain | 0.8314 | 0.0499 | 12.0441 | 4.3047 | 2.3839 | 0.0028 | 0.8978 |
| night/outside/all | joint | 0.8438 | 0.0491 | 12.7433 | 4.3335 | 2.4464 | 0.0037 | 0.8824 |
| night/outside/all | mlp | 0.8202 | 0.0428 | 16.3370 | 6.5597 | 2.9910 | 0.0072 | 0.8935 |
| night/outside/all | physics_calibrated | 0.7232 | 0.0422 | 10.1451 | 2.9135 | 2.6240 | 0.0008 | 0.9119 |
| night/outside/lt1500 | tab | 0.8335 | 0.0617 | 12.5248 | 3.5191 | 2.2212 | 0.0029 | 0.8952 |
| night/outside/lt1500 | vertical | 0.8333 | 0.0532 | 13.6925 | 4.1546 | 2.3877 | 0.0042 | 0.8817 |
| night/outside/lt1500 | terrain | 0.8362 | 0.0699 | 10.9056 | 3.1043 | 2.0472 | 0.0012 | 0.8978 |
| night/outside/lt1500 | joint | 0.8482 | 0.0633 | 11.7691 | 3.3632 | 2.1512 | 0.0022 | 0.8824 |
| night/outside/lt1500 | mlp | 0.8267 | 0.0559 | 12.3896 | 3.5667 | 2.3247 | 0.0027 | 0.8935 |
| night/outside/lt1500 | physics_calibrated | 0.7228 | 0.0427 | 10.6722 | 2.9682 | 2.7023 | 0.0008 | 0.9119 |
| night/regional/all | tab | 0.9121 | 0.1378 | 8.9769 | 1.2699 | 1.5747 | 0.0004 | 0.8821 |
| night/regional/all | vertical | 0.9154 | 0.1559 | 8.8236 | 1.2554 | 1.5208 | 0.0005 | 0.8611 |
| night/regional/all | terrain | 0.9082 | 0.1370 | 8.9789 | 1.2483 | 1.5996 | 0.0004 | 0.8821 |
| night/regional/all | joint | 0.9202 | 0.1666 | 8.8103 | 1.2404 | 1.5092 | 0.0005 | 0.8605 |
| night/regional/all | mlp | 0.9079 | 0.1346 | 9.0157 | 1.2749 | 1.6412 | 0.0005 | 0.8820 |
| night/regional/all | physics_calibrated | 0.7693 | 0.1054 | 9.1343 | 1.3954 | 2.1129 | 0.0006 | 0.8769 |
| night/regional/lt1500 | tab | 0.9153 | 0.1389 | 8.8579 | 1.2545 | 1.5686 | 0.0004 | 0.8807 |
| night/regional/lt1500 | vertical | 0.9183 | 0.1569 | 8.7048 | 1.2397 | 1.5140 | 0.0005 | 0.8594 |
| night/regional/lt1500 | terrain | 0.9116 | 0.1383 | 8.8590 | 1.2317 | 1.5935 | 0.0004 | 0.8806 |
| night/regional/lt1500 | joint | 0.9234 | 0.1680 | 8.6902 | 1.2237 | 1.5022 | 0.0005 | 0.8587 |
| night/regional/lt1500 | mlp | 0.9116 | 0.1361 | 8.8949 | 1.2596 | 1.6352 | 0.0005 | 0.8804 |
| night/regional/lt1500 | physics_calibrated | 0.7688 | 0.1050 | 9.0252 | 1.3918 | 2.1055 | 0.0006 | 0.8765 |
