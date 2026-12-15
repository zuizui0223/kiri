# Kiri | Below-station cloud and visibility

[Initial audit](https://github.com/zuizui0223/kiri/actions/runs/49668782165) · [Post hoc fallback](https://github.com/zuizui0223/kiri/actions/runs/49668984603) · [Metrics](evidence/fog_gate.json)

Keep both the environmental gate and the threshold fallback experimental. The gate loses to equal mixing in all four Brier comparisons. The fallback reduces wide-stack annual RMSE from 6.55 to 4.50 pp on 2023 nights. Removing the three diagnostic sites leaves only 13 switches and a Brier gain interval crossing zero. All five 2024 night switches and 12 of 17 day switches were observed fog. These are records, potentially clustered by site and day. Panels differ in geography and year.

ISD routine reports were matched by station and nearest UTC hour within 20 min. VIS and station elevation checked against archived labels and metadata. CIG uses accepted quality codes and heights below 22,000 m. Missing ceilings do not demonstrate clear sky. Near means an ERA5 sampled level within ±100 m of station elevation with total cloud fraction ≥0.1. Below means such cloud at any lower elevation. These indicators can overlap. Offsets are geopotential heights divided by gravity minus station elevation. They are not measured cloud bases or direct grid terrain errors. Zero near may reflect vertical sampling. At Izaña 25 of 45 high predictions have below-station cloud, and none of the 45 have near cloud. All 45 have VIS ≥10 km. The signal warrants a vertical representativeness check but does not establish CNN causality.

Local and wide are archived regional and expanded stacks. Constant and gate mix local with physical using opposite-panel labels excluding shared stations and 2° blocks. Gate uses standardized clipped elevation, lowest level offset, depression, wind, temperature and Gaussian-weighted cloud contact. Equal is 50:50. Guard and wide_guard switch their respective stacks to physical when below and not near. The latter rule was designed after inspecting the three sites. Annual figures compare sparse means with off-date annual reporting rates on eligible stations. No direct validation of MCI.

## 2023 night rows with wide probability ≥0.20

| Station | ID | Elev m | Median lowest offset m (all) | Rows | Fog | Median VIS m | VIS ≥10 km | Near | Below | Above within 100 m | Usable CIG | CIG ≤100 m | Physical | Local | Wide |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| KERINCI DEPATI PARB, ID | 96207099999 | 782.0 | -785.3 | 44 | 0 | 5000 | 0 | 30 | 31 | 28 | 26 | 0 | 0.080596 | 0.272758 | 0.614974 |
| IZANA, SP | 60010099999 | 2368.0 | -1584.7 | 45 | 0 | 20000 | 45 | 0 | 25 | 0 | 0 | 0 | 0.009345 | 0.125566 | 0.513649 |
| BAGUIO, RP | 98328099999 | 1295.7 | -672.3 | 30 | 1 | 6500 | 0 | 15 | 23 | 14 | 13 | 0 | 0.079039 | 0.323877 | 0.559576 |

## Pooled Brier and annual RMSE

| Panel | Fit | Brier | Brier excluding three | 3h pp | 1h pp |
|---|---|---:|---:|---:|---:|
| night 2023 | physical | 0.010145 | 0.010168 | 2.033213 | 1.061187 |
| night 2023 | local | 0.011853 | 0.010322 | 2.509373 | 0.769152 |
| night 2023 | equal | 0.010433 | 0.009954 | 1.992170 | 0.803507 |
| night 2023 | constant | 0.011639 | 0.010253 | 2.432107 | 0.759301 |
| night 2023 | gate | 0.011746 | 0.010238 | 2.492238 | 0.781553 |
| night 2023 | guard | 0.011583 | 0.010287 | 2.221380 | 0.774582 |
| night 2023 | wide | 0.018330 | 0.011293 | 6.550218 | 1.173598 |
| night 2023 | wide_guard | 0.015859 | 0.011188 | 4.504974 | 1.174514 |
| night 2024 | physical | 0.014007 | 0.014007 | 1.874180 | 1.260330 |
| night 2024 | local | 0.011126 | 0.011126 | 1.818489 | 0.842898 |
| night 2024 | equal | 0.012213 | 0.012213 | 1.780403 | 0.984370 |
| night 2024 | constant | 0.013301 | 0.013301 | 1.827142 | 1.153801 |
| night 2024 | gate | 0.013559 | 0.013559 | 1.801534 | 0.868226 |
| night 2024 | guard | 0.012514 | 0.012514 | 1.818489 | 0.842898 |
| night 2024 | wide | 0.013250 | 0.013250 | 1.331283 | 0.772569 |
| night 2024 | wide_guard | 0.014051 | 0.014051 | 1.331283 | 0.772569 |
| day 2023 | physical | 0.007989 | 0.008225 | 1.431770 | 0.537914 |
| day 2023 | local | 0.008227 | 0.007847 | 2.614001 | 0.695797 |
| day 2023 | equal | 0.007891 | 0.007965 | 1.522769 | 0.365558 |
| day 2023 | constant | 0.008141 | 0.007857 | 2.405340 | 0.624939 |
| day 2023 | gate | 0.008385 | 0.008015 | 2.687314 | 0.372757 |
| day 2023 | guard | 0.008163 | 0.007848 | 2.303796 | 0.697520 |
| day 2023 | wide | 0.007775 | 0.007985 | 1.272089 | 0.654440 |
| day 2023 | wide_guard | 0.007766 | 0.007987 | 1.252999 | 0.658853 |
| day 2024 | physical | 0.008435 | 0.008435 | 1.788383 | 0.900041 |
| day 2024 | local | 0.006885 | 0.006885 | 1.560682 | 0.943484 |
| day 2024 | equal | 0.007506 | 0.007506 | 1.630836 | 0.902684 |
| day 2024 | constant | 0.007693 | 0.007693 | 1.660121 | 0.898596 |
| day 2024 | gate | 0.007785 | 0.007785 | 1.624397 | 0.938599 |
| day 2024 | guard | 0.008089 | 0.008089 | 1.560682 | 0.943484 |
| day 2024 | wide | 0.006973 | 0.006973 | 1.380005 | 0.939017 |
| day 2024 | wide_guard | 0.007982 | 0.007982 | 1.380005 | 0.939017 |

## Paired fallback gain

Positive favors switching. 2,000 paired block bootstrap draws conditional on predictions.

| Panel | Fit | Subset | Switches | Events switched | Gain | Lower 95% | Upper 95% |
|---|---|---|---:|---:|---:|---:|---:|
| night 2023 | guard | all | 67 | 1 | 0.000270 | 0.000020 | 0.000609 |
| night 2023 | guard | exclude three | 13 | 0 | 0.000035 | -0.000003 | 0.000114 |
| night 2023 | wide_guard | all | 67 | 1 | 0.002471 | 0.000105 | 0.006792 |
| night 2023 | wide_guard | exclude three | 13 | 0 | 0.000105 | -0.000002 | 0.000334 |
| night 2024 | guard | all | 5 | 5 | -0.001389 | -0.004486 | 0.000000 |
| night 2024 | guard | exclude three | 5 | 5 | -0.001389 | -0.004486 | 0.000000 |
| night 2024 | wide_guard | all | 5 | 5 | -0.000801 | -0.002587 | 0.000000 |
| night 2024 | wide_guard | exclude three | 5 | 5 | -0.000801 | -0.002587 | 0.000000 |
| day 2023 | guard | all | 27 | 0 | 0.000064 | -0.000009 | 0.000213 |
| day 2023 | guard | exclude three | 5 | 0 | -0.000001 | -0.000004 | 0.000000 |
| day 2023 | wide_guard | all | 27 | 0 | 0.000009 | -0.000011 | 0.000042 |
| day 2023 | wide_guard | exclude three | 5 | 0 | -0.000002 | -0.000005 | 0.000000 |
| day 2024 | guard | all | 17 | 12 | -0.001204 | -0.003808 | 0.000000 |
| day 2024 | guard | exclude three | 17 | 12 | -0.001204 | -0.003808 | 0.000000 |
| day 2024 | wide_guard | all | 17 | 12 | -0.001009 | -0.003189 | 0.000000 |
| day 2024 | wide_guard | exclude three | 17 | 12 | -0.001009 | -0.003189 | 0.000000 |
