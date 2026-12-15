# Kiri | Joint event and station supervision

[Design](FOG_JOINT.md) · [Run 49667014012](https://github.com/zuizui0223/kiri/actions/runs/49667014012) · [Metrics](evidence/fog_joint.json)

Keep joint training experimental. Against the event-only wide stack, joint training increases 3-hour annual RMSE in all four panels. Brier improves in three panels but all three spatial intervals include zero. Night 2023 worsens with its spatial interval excluding zero. The single loss weight was chosen for a pilot. The auxiliary target constrains mean sigmoid before final stacking, so calibration can change the station means. Annual evaluation compares sampled predictions with same-year off-date reporting frequencies. Previously reviewed panels cannot establish transport to new regions or 90 m cloud immersion.

Night 2023 shows a wide versus local Brier increase of 0.006477. Non-events contribute +0.006701 and events offset 0.000224. Three sites account for 85.6% of the net increase. Surface temperature at or above freezing accounts for 94.0% and elevation at least 1,000 m for 52.4%. The strata overlap and cannot identify the causal process. At station 60010099999 the 3-hour off-date report rate was zero. Local, wide and joint means were 8.22%, 33.43% and 34.43%. Removing it yields 2.246, 4.579 and 5.311 pp RMSE respectively. Verify station and grid elevation, visibility reporting and cloud-base mismatch before interpreting high predicted contact as observed fog.

Archived comparator run 49572019858 was aligned by station and UTC slot with identical labels checked. Annual training targets were matched by both source panel and station. External stations and their 2-degree cells were excluded from training and calibration. Regional training and calibration retain distinct observations at overlapping sites.

## Model comparison

| Test | Fit | ROC AUC | AP | Brier | Sample RMSE pp | Annual 3h pp | Annual 1h pp |
|---|---|---:|---:|---:|---:|---:|---:|
| day, 2024 | local | 0.930662 | 0.495340 | 0.006885 | 3.251255 | 1.560682 | 0.943484 |
| day, 2024 | wide | 0.924188 | 0.458724 | 0.006973 | 4.001491 | 1.380005 | 0.939017 |
| day, 2024 | joint | 0.926349 | 0.524293 | 0.006336 | 3.202763 | 1.425539 | 0.897059 |
| day, 2023 | local | 0.890264 | 0.085768 | 0.008227 | 2.827531 | 2.614001 | 0.695797 |
| day, 2023 | wide | 0.870261 | 0.118123 | 0.007775 | 2.029739 | 1.272089 | 0.654440 |
| day, 2023 | joint | 0.885043 | 0.125888 | 0.007728 | 1.991851 | 1.300538 | 0.678056 |
| night, 2023 | local | 0.845946 | 0.060988 | 0.011853 | 3.679248 | 2.509373 | 0.769152 |
| night, 2023 | wide | 0.842727 | 0.046187 | 0.018330 | 6.392048 | 6.550218 | 1.173598 |
| night, 2023 | joint | 0.831324 | 0.041886 | 0.019566 | 6.914439 | 7.165916 | 1.153378 |
| night, 2024 | local | 0.880141 | 0.397054 | 0.011126 | 3.977153 | 1.818489 | 0.842898 |
| night, 2024 | wide | 0.853380 | 0.147421 | 0.013250 | 5.437140 | 1.331283 | 0.772569 |
| night, 2024 | joint | 0.878886 | 0.199485 | 0.012729 | 5.082021 | 1.369554 | 0.828023 |

## 95% paired Brier gain intervals

Positive favors joint. Separate block and date bootstrap with 2,000 replicates conditional on fitted models.

| Test | Annual training sites | Local minus joint by block | Wide minus joint by block | Wide minus joint by day |
|---|---:|---|---|---|
| day, 2024 | 394 | 0.000047 to 0.001382 | -0.000159 to 0.002163 | 0.000222 to 0.001094 |
| day, 2023 | 376 | -0.000148 to 0.001702 | -0.000070 to 0.000180 | -0.000045 to 0.000163 |
| night, 2023 | 362 | -0.016832 to -0.001123 | -0.002947 to -0.000133 | -0.001507 to -0.000967 |
| night, 2024 | 377 | -0.004074 to -0.000261 | -0.000142 to 0.001657 | 0.000126 to 0.000937 |

## Where wide lost accuracy against local

Contributions to pooled Brier increase by observed class. Drop 3 is the residual mean increase after removing the three highest signed station contributions. Peak is the station with largest squared annual error under wide and its fraction of total squared annual error. These are post hoc diagnostics.

| Test | No fog | Fog | Site 1 | Site 2 | Site 3 | Drop 3 | Peak | Fraction |
|---|---:|---:|---|---|---|---:|---|---:|
| day, 2024 | -0.000148 | 0.000237 | 57776099999 | 89034099999 | 88963099999 | -0.000253 | 89056099999 | 0.473169 |
| day, 2023 | -0.000616 | 0.000164 | 98433099999 | 25034099999 | 20471099999 | -0.000575 | 88968099999 | 0.549814 |
| night, 2023 | 0.006701 | -0.000224 | 96207099999 | 60010099999 | 98328099999 | 0.000971 | 60010099999 | 0.521043 |
| night, 2024 | 0.000712 | 0.001413 | 57776099999 | 23022099999 | 72220804224 | 0.000336 | 24959099999 | 0.708258 |

## Conditions

Moist means surface depression below 2 K, calm means wind below 2 m/s, cold means below 273.15 K, high means elevation at least 1,000 m. Groups overlap across variables. Each contribution divides by the full panel size.

| Test | Indicator | Value | Rows | Events | Local mean | Wide mean | Contribution |
|---|---|---|---:|---:|---:|---:|---:|
| day, 2024 | moist | False | 2855 | 12 | 0.005684 | 0.005173 | 0.000347 |
| day, 2024 | moist | True | 508 | 17 | 0.030515 | 0.029335 | -0.000259 |
| day, 2024 | calm | False | 2522 | 23 | 0.010047 | 0.008805 | 0.000081 |
| day, 2024 | calm | True | 841 | 6 | 0.007600 | 0.008876 | 0.000008 |
| day, 2024 | cold | False | 2905 | 28 | 0.008665 | 0.007468 | 0.000083 |
| day, 2024 | cold | True | 458 | 1 | 0.014319 | 0.017415 | 0.000005 |
| day, 2024 | high | False | 3131 | 12 | 0.007764 | 0.007836 | -0.000224 |
| day, 2024 | high | True | 232 | 17 | 0.031994 | 0.022140 | 0.000312 |
| day, 2023 | moist | False | 5693 | 23 | 0.006118 | 0.003671 | -0.000537 |
| day, 2023 | moist | True | 714 | 30 | 0.032366 | 0.033190 | 0.000085 |
| day, 2023 | calm | False | 4308 | 32 | 0.010018 | 0.008053 | -0.000355 |
| day, 2023 | calm | True | 2099 | 21 | 0.007043 | 0.004719 | -0.000097 |
| day, 2023 | cold | False | 5656 | 49 | 0.009143 | 0.007001 | -0.000456 |
| day, 2023 | cold | True | 751 | 4 | 0.008292 | 0.006655 | 0.000004 |
| day, 2023 | high | False | 5262 | 48 | 0.007227 | 0.007439 | 0.000139 |
| day, 2023 | high | True | 1145 | 5 | 0.017390 | 0.004762 | -0.000591 |
| night, 2023 | moist | False | 4442 | 8 | 0.006236 | 0.011213 | 0.002044 |
| night, 2023 | moist | True | 1582 | 54 | 0.042581 | 0.064142 | 0.004433 |
| night, 2023 | calm | False | 3588 | 39 | 0.011332 | 0.018054 | 0.002553 |
| night, 2023 | calm | True | 2436 | 23 | 0.022333 | 0.035510 | 0.003924 |
| night, 2023 | cold | False | 4502 | 41 | 0.018282 | 0.028208 | 0.006087 |
| night, 2023 | cold | True | 1522 | 21 | 0.008383 | 0.015957 | 0.000391 |
| night, 2023 | high | False | 4939 | 57 | 0.013907 | 0.019069 | 0.003084 |
| night, 2023 | high | True | 1085 | 5 | 0.024311 | 0.052624 | 0.003393 |
| night, 2024 | moist | False | 2008 | 16 | 0.004734 | 0.003135 | 0.001014 |
| night, 2024 | moist | True | 938 | 26 | 0.024791 | 0.026611 | 0.001111 |
| night, 2024 | calm | False | 2070 | 21 | 0.009669 | 0.011225 | 0.001344 |
| night, 2024 | calm | True | 876 | 21 | 0.014550 | 0.009156 | 0.000781 |
| night, 2024 | cold | False | 2164 | 34 | 0.012679 | 0.007874 | 0.001557 |
| night, 2024 | cold | True | 782 | 8 | 0.006809 | 0.018181 | 0.000568 |
| night, 2024 | high | False | 2867 | 23 | 0.008778 | 0.010112 | 0.000518 |
| night, 2024 | high | True | 79 | 19 | 0.096151 | 0.028657 | 0.001606 |
