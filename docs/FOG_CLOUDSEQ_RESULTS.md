# Kiri | Does recent cloud structure improve station prediction?

[Design](FOG_CLOUDSEQ_DESIGN.md) · [Acquisition](https://github.com/zuizui0223/kiri/actions/runs/49763150121) · [Run](https://github.com/zuizui0223/kiri/actions/runs/49763293128) · [Data](evidence/fog_cloudseq.json)

Compared with the same-run base, ordered cloud profiles lower Brier and three-hour off-date annual RMSE in all four reviewed panels. All eight paired spatial 95% intervals include zero. The simpler historical mean scores better for both night panels on Brier. The 2024 night improvement reverses without 57776099999. Both night annual comparisons reverse with the hourly reference on a smaller eligible subset. At Izaña (0/75 night positives), mean prediction drops from 7.36% to 6.78%, still above the physical proxy's 0.93%. No deployment.

The 18 levels were projected to seven relative heights. Lowest-level height and fraction checks passed on 19,067 night and 10,633 day overlapping input rows including training and calibration. These are sampled predictions of visibility-defined fog. Annual RMSE in percentage points compares sample means with same-year off-date station reports. Years and sites vary together and these panels have been examined repeatedly. No direct cloud boundary motion or independent validation of mountain cloud immersion.

## Held-out reports

| Test | Fit | Brier | Omit Brier | ROC AUC | AP | Annual 3h pp | Annual 1h pp |
|---|---|---:|---:|---:|---:|---:|---:|
| night 2024 | physical | 0.014007 | 0.007857 | 0.638217 | 0.038472 | 1.874 | 1.260 |
| night 2024 | base | 0.011223 | 0.007549 | 0.879723 | 0.385262 | 1.804 | 0.844 |
| night 2024 | current | 0.011264 | 0.007532 | 0.878288 | 0.367043 | 1.801 | 0.867 |
| night 2024 | cloud | 0.010705 | 0.007590 | 0.880772 | 0.421449 | 1.782 | 0.887 |
| night 2024 | unordered | 0.010581 | 0.007559 | 0.880411 | 0.436731 | 1.784 | 0.865 |
| night 2023 | physical | 0.010145 | 0.010168 | 0.723159 | 0.042174 | 2.033 | 1.061 |
| night 2023 | base | 0.011805 | 0.010283 | 0.846371 | 0.061007 | 2.448 | 0.795 |
| night 2023 | current | 0.011937 | 0.010285 | 0.848679 | 0.062434 | 2.402 | 0.815 |
| night 2023 | cloud | 0.011726 | 0.010253 | 0.838206 | 0.058965 | 2.358 | 0.830 |
| night 2023 | unordered | 0.011488 | 0.010170 | 0.847331 | 0.060678 | 2.347 | 0.791 |
| day 2024 | physical | 0.008435 | 0.003558 | 0.771875 | 0.039223 | 1.788 | 0.900 |
| day 2024 | base | 0.006813 | 0.003572 | 0.930238 | 0.506448 | 1.554 | 0.942 |
| day 2024 | current | 0.006695 | 0.003565 | 0.929256 | 0.532483 | 1.554 | 0.943 |
| day 2024 | cloud | 0.006514 | 0.003565 | 0.930993 | 0.538001 | 1.486 | 0.924 |
| day 2024 | unordered | 0.006737 | 0.003553 | 0.930993 | 0.505429 | 1.544 | 0.940 |
| day 2023 | physical | 0.007989 | 0.008225 | 0.763198 | 0.058035 | 1.432 | 0.538 |
| day 2023 | base | 0.008227 | 0.007847 | 0.890264 | 0.085768 | 2.614 | 0.696 |
| day 2023 | current | 0.008214 | 0.007836 | 0.889462 | 0.087994 | 2.633 | 0.654 |
| day 2023 | cloud | 0.008152 | 0.007838 | 0.889967 | 0.091269 | 2.476 | 0.647 |
| day 2023 | unordered | 0.008163 | 0.007840 | 0.887253 | 0.089162 | 2.490 | 0.663 |

## Paired Brier differences

Positive favors the second fit. 95% percentile intervals resample 2-degree blocks conditional on fitted models. Omit removes previously flagged stations in each panel.

| Test | Pair | Gain | Low | High | Omit gain |
|---|---|---:|---:|---:|---:|
| night 2024 | base_cloud | 0.000519 | -0.000087 | 0.001834 | -0.000041 |
| night 2024 | current_cloud | 0.000559 | -0.000112 | 0.002012 | -0.000058 |
| night 2024 | unordered_cloud | -0.000124 | -0.000357 | 0.000018 | -0.000031 |
| night 2024 | base_current | -0.000040 | -0.000186 | 0.000052 | 0.000017 |
| night 2023 | base_cloud | 0.000079 | -0.000087 | 0.000270 | 0.000030 |
| night 2023 | current_cloud | 0.000211 | -0.000074 | 0.000585 | 0.000032 |
| night 2023 | unordered_cloud | -0.000237 | -0.000617 | 0.000049 | -0.000083 |
| night 2023 | base_current | -0.000132 | -0.000416 | 0.000101 | -0.000002 |
| day 2024 | base_cloud | 0.000299 | -0.000025 | 0.000947 | 0.000008 |
| day 2024 | current_cloud | 0.000181 | -0.000030 | 0.000585 | 0.000000 |
| day 2024 | unordered_cloud | 0.000223 | -0.000030 | 0.000741 | -0.000011 |
| day 2024 | base_current | 0.000118 | -0.000007 | 0.000366 | 0.000008 |
| day 2023 | base_cloud | 0.000075 | -0.000038 | 0.000231 | 0.000009 |
| day 2023 | current_cloud | 0.000062 | -0.000047 | 0.000222 | -0.000002 |
| day 2023 | unordered_cloud | 0.000011 | -0.000038 | 0.000066 | 0.000002 |
| day 2023 | base_current | 0.000013 | -0.000014 | 0.000041 | 0.000011 |

## Mean probability by diagnostic site

| Test | ID | n | Events | Physical | Base | Current | Cloud | Unordered |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| night 2024 | 57776099999 | 43 | 19 | 0.011637 | 0.166991 | 0.158211 | 0.214766 | 0.227592 |
| night 2023 | 60010099999 | 75 | 0 | 0.009345 | 0.073628 | 0.062513 | 0.067850 | 0.083685 |
| night 2023 | 96207099999 | 104 | 0 | 0.043550 | 0.121363 | 0.123595 | 0.115751 | 0.105392 |
| night 2023 | 98328099999 | 71 | 2 | 0.043631 | 0.144533 | 0.145005 | 0.126600 | 0.121778 |
| day 2024 | 57776099999 | 42 | 17 | 0.009483 | 0.170040 | 0.176864 | 0.182763 | 0.154710 |
| day 2023 | 60010099999 | 73 | 0 | 0.004562 | 0.216194 | 0.217702 | 0.207987 | 0.206823 |
| day 2023 | 96207099999 | 81 | 0 | 0.024388 | 0.012489 | 0.009809 | 0.009434 | 0.008976 |
| day 2023 | 98328099999 | 50 | 0 | 0.027830 | 0.031171 | 0.023138 | 0.022151 | 0.019784 |
