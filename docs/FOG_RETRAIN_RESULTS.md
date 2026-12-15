# Kiri | External donor CNN retraining

[Run 49572019858](https://github.com/zuizui0223/kiri/actions/runs/49572019858) · [Design](FOG_RETRAIN.md) · [Exact metrics](evidence/fog_retrain.json)

**Keep the regional stack as the current comparator.** Night Brier loss increased in both transfers with both block and date intervals excluding zero. Even before stacking, calibrated residual CNN Brier loss increased and average precision fell at night despite nearly unchanged ROC AUC. Stacking alone cannot account for this pattern. Daytime changes in Brier are uncertain across spatial blocks. The regional stack beats the physical proxy on ROC AUC in all four panels, but its 2023 Brier scores are worse.

The expanded stack lowers annual site RMSE in three of four panels at both reporting steps. Night 2023 worsens substantially. No uniform deployment or inference to 90 m cloud immersion. A direct next diagnostic is separating positive and negative Brier contributions by station and comparing fixed-update training budgets.

Both models use identical regional prior and calibration rows. Regional train/calibration share 359 night and 360 day sites on separate observation keys. External tests share neither stations nor 2-degree cells with either stage. Local and wide denote logistic stacks combining physical proxy and CNN. Suffix _cnn denotes calibrated residual network without stacking. Wide also refits normalization, uses more optimizer steps at fixed epochs and refits calibration coefficients. Previously inspected panels, differing year and geography, reciprocal training, few events. No fresh holdout. The refitted local baseline can differ from archived results because of the split and numerical training path. Annual comparisons use within-run baselines.

## Panel counts

| Test | Rows | Sites | Blocks | Events | Donor rows | Donor sites | Donor blocks | Donor events |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| day, 2023 | 6407 | 99 | 95 | 53 | 3038 | 57 | 54 | 27 |
| day, 2024 | 3363 | 63 | 59 | 29 | 6065 | 94 | 90 | 51 |
| night, 2024 | 2946 | 56 | 52 | 42 | 5747 | 83 | 81 | 53 |
| night, 2023 | 6024 | 87 | 85 | 62 | 2705 | 51 | 48 | 37 |

## Observations on sampled dates

| Test | Model | ROC AUC | Average precision | Brier | Site RMSE pp |
|---|---|---:|---:|---:|---:|
| day, 2023 | physical | 0.763198 | 0.058035 | 0.007989 | 2.039950 |
| day, 2023 | local_cnn | 0.882525 | 0.053931 | 0.009001 | 3.688144 |
| day, 2023 | wide_cnn | 0.859111 | 0.071413 | 0.007962 | 2.222626 |
| day, 2023 | local | 0.890264 | 0.085768 | 0.008227 | 2.827531 |
| day, 2023 | wide | 0.870261 | 0.118123 | 0.007775 | 2.029739 |
| day, 2024 | physical | 0.771875 | 0.039223 | 0.008435 | 5.107979 |
| day, 2024 | local_cnn | 0.917744 | 0.442589 | 0.007023 | 2.892427 |
| day, 2024 | wide_cnn | 0.918240 | 0.457461 | 0.006970 | 3.873046 |
| day, 2024 | local | 0.930662 | 0.495340 | 0.006885 | 3.251255 |
| day, 2024 | wide | 0.924188 | 0.458724 | 0.006973 | 4.001491 |
| night, 2024 | physical | 0.638217 | 0.038472 | 0.014007 | 6.095304 |
| night, 2024 | local_cnn | 0.856069 | 0.461404 | 0.010592 | 3.244277 |
| night, 2024 | wide_cnn | 0.855552 | 0.195495 | 0.012762 | 5.296046 |
| night, 2024 | local | 0.880141 | 0.397054 | 0.011126 | 3.977153 |
| night, 2024 | wide | 0.853380 | 0.147421 | 0.013250 | 5.437140 |
| night, 2023 | physical | 0.723159 | 0.042174 | 0.010145 | 2.913472 |
| night, 2023 | local_cnn | 0.829985 | 0.052852 | 0.010800 | 3.458696 |
| night, 2023 | wide_cnn | 0.830464 | 0.039274 | 0.016512 | 6.384568 |
| night, 2023 | local | 0.845946 | 0.060988 | 0.011853 | 3.679248 |
| night, 2023 | wide | 0.842727 | 0.046187 | 0.018330 | 6.392048 |

## Paired Brier gains

Positive favors the expanded stack. Separate 95% percentile intervals resample 2-degree blocks or days 2,000 times with predictions held fixed. No correction for multiple comparisons.

| Test | Local minus wide | Block CI | Day CI | Physical minus wide | Block CI |
|---|---:|---|---|---:|---|
| day, 2023 | 0.000452 | -0.000229 to 0.001715 | 0.000261 to 0.000652 | 0.000214 | -0.000118 to 0.000631 |
| day, 2024 | -0.000089 | -0.000933 to 0.000544 | -0.000588 to 0.000450 | 0.001462 | -0.000184 to 0.004417 |
| night, 2024 | -0.002125 | -0.005701 to -0.000240 | -0.003157 to -0.001186 | 0.000756 | -0.000583 to 0.003068 |
| night, 2023 | -0.006477 | -0.014086 to -0.000872 | -0.007775 to -0.005209 | -0.008185 | -0.017752 to -0.001062 |

## Station RMSE against off-date annual rates (percentage points)

Sampled-date predicted means compared with eligible same-year report rates excluding sampled dates. These are sparse predictions, not continuous hourly reconstructions.

| Test | Report step h | Sites | Physical | Local stack | Wide stack |
|---|---:|---:|---:|---:|---:|
| day, 2023 | 3 | 58 | 1.431770 | 2.614001 | 1.272089 |
| day, 2023 | 1 | 25 | 0.537914 | 0.695797 | 0.654440 |
| day, 2024 | 3 | 43 | 1.788383 | 1.560682 | 1.380005 |
| day, 2024 | 1 | 27 | 0.900041 | 0.943484 | 0.939017 |
| night, 2024 | 3 | 36 | 1.874180 | 1.818489 | 1.331283 |
| night, 2024 | 1 | 24 | 1.260330 | 0.842898 | 0.772569 |
| night, 2023 | 3 | 50 | 2.033213 | 2.509373 | 6.550218 |
| night, 2023 | 1 | 22 | 1.061187 | 0.769152 | 1.173598 |
