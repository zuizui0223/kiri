# Kiri neural pilot results

[Successful run](https://github.com/zuizui0223/kiri/actions/runs/49434953982) · [Row predictions and metrics](https://github.com/zuizui0223/kiri/actions/runs/49434953982/artifacts/16831615033) · [Design](FOG_MLP_PILOT.md) · [Full results](evidence/fog_mlp.json)

The augmented outside-region comparison did not establish a neural probability gain. At night the physical-offset MLP increased AUC from 0.8329 to 0.8462 but increased Brier error from 0.015260 to 0.016070. The block interval for error reduction spans zero. Restricting to unseen blocks preserves this pattern. Daytime augmentation was skipped because only four extra calibration reports were positive, below the existing five-report minimum.

Regional training gave a promising secondary result outside the region by day. Plain MLP reduced Brier error by 28.51% versus XGBoost and increased average precision from 0.0243 to 0.0581. The calibrated physical proxy still scored better on Brier (0.007779) and site RMSE (2.01 percentage points versus 3.69 for MLP). These results vary by panel. Earlier partial runs are excluded from the table. Small differences appeared across runners despite fixed seeds.

A post hoc decomposition of the daytime outside-region XGB to MLP contrast assigns 84.4% of the total squared-error reduction to five sites at or above 1,500 m. Compute this as the high-group Brier difference times its sample size, divided by the corresponding all-site product. Removing these sites leaves a Brier gain of 0.000586. All 302 high reports were negative, so this contribution measures reduced overprediction. No elevation subgroup passes the sample minimum. The products remain unchanged.

## Scores

Each model cell gives ROC-AUC / Brier × 1,000. Gain is offset XGBoost minus offset MLP on the Brier scale × 1,000. The intervals use 2-degree block resampling. Subsets overlap. The 2023 panel is outside the region and 2020 is regional. NA indicates a single observed class.

| Day/night, training, test year, subset | Sites with fog / sites | Reports with fog / reports | Meets minimum | XGB + offset | MLP + offset | MLP | XGB | HGB | Brier gain × 1,000 [95% interval] |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| day/regional/2020/all | 45 / 192 | 63 / 12985 | yes | 0.9359 / 4.637 | 0.9297 / 4.672 | 0.9253 / 4.678 | 0.9353 / 4.625 | 0.9263 / 4.661 | -0.035 [-0.156, 0.077] |
| day/regional/2020/ge500 | 0 / 17 | 0 / 1006 | no | NA / 0.035 | NA / 0.056 | NA / 0.061 | NA / 0.055 | NA / 0.071 | -0.021 [-0.063, 0.023] |
| day/regional/2020/ge1500 | 0 / 3 | 0 / 97 | no | NA / 0.012 | NA / 0.033 | NA / 0.023 | NA / 0.034 | NA / 0.016 | -0.021 [-0.022, -0.001] |
| day/regional/2020/unseen_block | 45 / 192 | 63 / 12985 | yes | 0.9359 / 4.637 | 0.9297 / 4.672 | 0.9253 / 4.678 | 0.9353 / 4.625 | 0.9263 / 4.661 | -0.035 [-0.156, 0.077] |
| day/regional/2023/all | 15 / 102 | 53 / 6582 | yes | 0.7751 / 11.994 | 0.8910 / 9.478 | 0.8969 / 8.978 | 0.7904 / 12.558 | 0.7728 / 10.403 | 2.516 [0.460, 6.058] |
| day/regional/2023/ge500 | 6 / 41 | 27 / 2856 | no | 0.6690 / 18.754 | 0.8483 / 13.743 | 0.8606 / 12.497 | 0.6657 / 20.358 | 0.6336 / 15.278 | 5.011 [0.434, 13.631] |
| day/regional/2023/ge1500 | 0 / 5 | 0 / 302 | no | NA / 78.725 | NA / 41.821 | NA / 31.070 | NA / 96.926 | NA / 54.051 | 36.904 [2.003, 108.612] |
| day/regional/2023/unseen_block | 15 / 102 | 53 / 6582 | yes | 0.7751 / 11.994 | 0.8910 / 9.478 | 0.8969 / 8.978 | 0.7904 / 12.558 | 0.7728 / 10.403 | 2.516 [0.460, 6.058] |
| night/regional/2020/all | 90 / 192 | 144 / 14823 | yes | 0.9113 / 8.866 | 0.9074 / 9.014 | 0.9087 / 9.008 | 0.9100 / 8.977 | 0.9153 / 8.913 | -0.147 [-0.340, 0.038] |
| night/regional/2020/ge500 | 6 / 17 | 9 / 1151 | no | 0.7355 / 7.508 | 0.8623 / 7.539 | 0.8652 / 7.525 | 0.7660 / 7.468 | 0.8848 / 7.371 | -0.030 [-0.250, 0.216] |
| night/regional/2020/ge1500 | 1 / 3 | 3 / 122 | no | 0.7017 / 22.575 | 0.9160 / 23.321 | 0.9272 / 23.153 | 0.7731 / 22.113 | 0.8515 / 21.957 | -0.747 [-0.785, 0.001] |
| night/regional/2020/unseen_block | 90 / 192 | 144 / 14823 | yes | 0.9113 / 8.866 | 0.9074 / 9.014 | 0.9087 / 9.008 | 0.9100 / 8.977 | 0.9153 / 8.913 | -0.147 [-0.340, 0.038] |
| night/regional/2023/all | 20 / 90 | 62 / 6188 | yes | 0.8067 / 16.142 | 0.8382 / 16.136 | 0.8395 / 16.684 | 0.8128 / 15.091 | 0.8226 / 14.921 | 0.006 [-1.400, 1.375] |
| night/regional/2023/ge500 | 6 / 37 | 15 / 2689 | no | 0.8336 / 20.744 | 0.8591 / 20.439 | 0.8678 / 21.664 | 0.8430 / 18.525 | 0.8233 / 17.913 | 0.305 [-3.043, 3.418] |
| night/regional/2023/ge1500 | 0 / 4 | 0 / 304 | no | NA / 98.240 | NA / 93.538 | NA / 103.678 | NA / 107.617 | NA / 103.578 | 4.702 [1.801, 8.181] |
| night/regional/2023/unseen_block | 20 / 90 | 62 / 6188 | yes | 0.8067 / 16.142 | 0.8382 / 16.136 | 0.8395 / 16.684 | 0.8128 / 15.091 | 0.8226 / 14.921 | 0.006 [-1.400, 1.375] |
| night/augmented/2020/all | 90 / 192 | 144 / 14823 | yes | 0.9074 / 8.789 | 0.9066 / 9.034 | 0.9097 / 9.037 | 0.9078 / 8.853 | 0.9162 / 8.952 | -0.245 [-0.481, -0.034] |
| night/augmented/2020/ge500 | 6 / 17 | 9 / 1151 | no | 0.7837 / 7.664 | 0.8655 / 7.550 | 0.8625 / 7.550 | 0.7898 / 7.693 | 0.8255 / 7.560 | 0.114 [-0.201, 0.231] |
| night/augmented/2020/ge1500 | 1 / 3 | 3 / 122 | no | 0.7549 / 23.873 | 0.9104 / 22.958 | 0.9048 / 23.008 | 0.7171 / 23.761 | 0.7507 / 22.418 | 0.915 [0.001, 0.962] |
| night/augmented/2020/unseen_block | 90 / 192 | 144 / 14823 | yes | 0.9074 / 8.789 | 0.9066 / 9.034 | 0.9097 / 9.037 | 0.9078 / 8.853 | 0.9162 / 8.952 | -0.245 [-0.481, -0.034] |
| night/augmented/2023/all | 20 / 90 | 62 / 6188 | yes | 0.8329 / 15.260 | 0.8462 / 16.070 | 0.8467 / 16.694 | 0.8354 / 15.409 | 0.8732 / 15.824 | -0.810 [-4.023, 1.978] |
| night/augmented/2023/ge500 | 6 / 37 | 15 / 2689 | no | 0.8351 / 18.944 | 0.8477 / 20.567 | 0.8471 / 22.102 | 0.8366 / 19.420 | 0.8428 / 20.437 | -1.623 [-9.034, 4.789] |
| night/augmented/2023/ge1500 | 0 / 4 | 0 / 304 | no | NA / 104.705 | NA / 88.308 | NA / 93.519 | NA / 118.272 | NA / 126.691 | 16.397 [0.265, 47.528] |
| night/augmented/2023/unseen_block | 19 / 86 | 53 / 5911 | yes | 0.8437 / 14.544 | 0.8538 / 15.356 | 0.8559 / 16.000 | 0.8443 / 14.711 | 0.8747 / 15.128 | -0.812 [-4.240, 2.079] |

The successful job reloaded predictions and verified counts, Brier and rank-based AUC for all 24 groups. These exploratory findings concern sampled station reports.
