# Satellite contact ablation at mountain stations

Protocol: docs/SAT_CONTACT_ABLATION_PLAN.md (fixed before extraction). S0 cloud mask; S1 + liquid top (day 3.9 µm reflectance ≥ 0.10, night BT10.4−BT3.9 ≥ 2 K); S2 + station inside ERA5 cloud base … Himawari cloud top.

Station-times with satellite data 12040 at 14 stations; with fog truth 7113, fog events 112; with RH 9981.

## Fog, primary variant

|Subset|Period|Stage|n|Events|Hit rate|False alarm|Balanced acc.|κ|Freq. bias|Visible share|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|all times|all|S0|7113|112|0.75|0.98|0.58|0.01|37.41|0.62|
|all times|all|S1|7113|112|0.37|0.97|0.58|0.02|13.53|0.62|
|all times|all|S2|7113|112|0.19|0.92|0.58|0.09|2.30|0.62|
|all times|day|S0|3640|54|0.78|0.98|0.59|0.01|40.85|0.72|
|all times|day|S1|3640|54|0.54|0.98|0.61|0.02|21.93|0.72|
|all times|day|S2|3640|54|0.26|0.93|0.60|0.09|3.56|0.72|
|all times|night|S0|2981|42|0.79|0.98|0.61|0.01|41.00|0.50|
|all times|night|S1|2981|42|0.19|0.97|0.55|0.03|5.83|0.50|
|all times|night|S2|2981|42|0.10|0.91|0.54|0.08|1.07|0.50|
|visible times|all|S0|4438|69|0.59|0.97|0.63|0.02|21.96|0.62|
|visible times|all|S1|4438|69|0.59|0.97|0.63|0.02|21.96|0.62|
|visible times|all|S2|4438|69|0.30|0.92|0.63|0.11|3.74|0.62|
|visible times|day|S0|2618|41|0.71|0.98|0.63|0.02|28.88|0.72|
|visible times|day|S1|2618|41|0.71|0.98|0.63|0.02|28.88|0.72|
|visible times|day|S2|2618|41|0.34|0.93|0.64|0.10|4.68|0.72|
|visible times|night|S0|1504|17|0.47|0.97|0.66|0.04|14.41|0.50|
|visible times|night|S1|1504|17|0.47|0.97|0.66|0.04|14.41|0.50|
|visible times|night|S2|1504|17|0.24|0.91|0.60|0.11|2.65|0.50|

## Stage differences (fog, all times, all stations; station×day block bootstrap, 10,000 resamples)

|Difference|Point|95% interval|
|---|---:|---|
|S1-S0 kappa|+0.013|+0.001 to +0.025|
|S1-S0 bal_acc|-0.004|-0.054 to +0.048|
|S2-S1 kappa|+0.072|+0.037 to +0.109|
|S2-S1 bal_acc|-0.001|-0.038 to +0.033|
|S2-S0 kappa|+0.085|+0.043 to +0.128|
|S2-S0 bal_acc|-0.005|-0.053 to +0.048|

## All variants and targets (all times, all periods, all stations)

|Variant|Target|Stage|n|Events|Hit rate|False alarm|Balanced acc.|κ|
|---|---|---|---:|---:|---:|---:|---:|---:|
|primary (pixel, ERA5 base)|fog|S0|7113|112|0.75|0.98|0.58|0.01|
|primary (pixel, ERA5 base)|fog|S1|7113|112|0.37|0.97|0.58|0.02|
|primary (pixel, ERA5 base)|fog|S2|7113|112|0.19|0.92|0.58|0.09|
|primary (pixel, ERA5 base)|RH ≥ 98 %|S0|9981|1551|0.75|0.80|0.59|0.09|
|primary (pixel, ERA5 base)|RH ≥ 98 %|S1|9981|1551|0.27|0.81|0.53|0.05|
|primary (pixel, ERA5 base)|RH ≥ 98 %|S2|9981|1551|0.18|0.60|0.57|0.17|
|3×3 window|fog|S0|7113|112|0.88|0.98|0.59|0.01|
|3×3 window|fog|S1|7113|112|0.51|0.98|0.59|0.02|
|3×3 window|fog|S2|7113|112|0.24|0.93|0.59|0.08|
|3×3 window|RH ≥ 98 %|S0|9981|1551|0.82|0.82|0.57|0.06|
|3×3 window|RH ≥ 98 %|S1|9981|1551|0.38|0.83|0.52|0.03|
|3×3 window|RH ≥ 98 %|S2|9981|1551|0.25|0.64|0.58|0.19|
|adiabatic base (IR τ, re 10 µm)|fog|S0|7113|112|0.75|0.98|0.58|0.01|
|adiabatic base (IR τ, re 10 µm)|fog|S1|7113|112|0.37|0.97|0.58|0.02|
|adiabatic base (IR τ, re 10 µm)|fog|S2|7113|112|0.01|0.98|0.50|0.00|
|adiabatic base (IR τ, re 10 µm)|RH ≥ 98 %|S0|9981|1551|0.75|0.80|0.59|0.09|
|adiabatic base (IR τ, re 10 µm)|RH ≥ 98 %|S1|9981|1551|0.27|0.81|0.53|0.05|
|adiabatic base (IR τ, re 10 µm)|RH ≥ 98 %|S2|9981|1551|0.01|0.85|0.50|-0.00|

## Fog by country (primary, all times)

|Country|Stage|n|Events|Hit rate|False alarm|κ|
|---|---|---:|---:|---:|---:|---:|
|JP|S0|6827|93|0.76|0.98|0.01|
|JP|S1|6827|93|0.32|0.98|0.01|
|JP|S2|6827|93|0.12|0.94|0.06|
|TW|S0|286|19|0.68|0.93|0.01|
|TW|S1|286|19|0.58|0.89|0.09|
|TW|S2|286|19|0.53|0.87|0.12|
Extraction run 50682704129; scoring run 50684102594, commit 05bf81a1939f26058bffa8158cbd0ab1c7cf75e7.
