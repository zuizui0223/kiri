# Public cloud data versus kiri on mountain truth

Protocol: docs/PUBLIC_BENCHMARK_PLAN.md (fixed before computing). Spearman with 95% site-bootstrap interval; leave-one-site-out calibration logit(y) = a + b·logit(x) (+ country intercept). MAE: panel A and D days per year, B and C percentage points. 'Common set' = sites where every predictor is available.

## A_fog_days_mountain

Sites 10; common set 9 (contact 3); available: EarthEnv cloud 1 km 10, kiri Sentinel-2 cloud 20 m 9, kiri MCI 90 m 10

|Set|Predictor|n|Spearman (95% CI)|MAE contact|MAE all|
|---|---|---:|---|---:|---:|
|common set|constant|9|—|96.86|61.19|
|common set|elevation only|9|0.63 (-0.19 to 0.95)|93.98|53.66|
|common set|EarthEnv cloud 1 km|9|0.68 (-0.03 to 0.95)|88.04|52.47|
|common set|kiri Sentinel-2 cloud 20 m|9|0.12 (-0.67 to 0.86)|94.65|59.67|
|common set|kiri MCI 90 m|9|0.68 (-0.11 to 1.00)|114.08|62.05|
|earthenv own set|EarthEnv cloud 1 km|10|0.73 (0.16 to 0.96)|73.14|50.32|
|mci own set|kiri MCI 90 m|10|0.68 (0.01 to 0.99)|105.12|64.00|

## B_hourly_fog

Sites 13; common set 10 (contact 3); available: EarthEnv cloud 1 km 13, kiri Sentinel-2 cloud 20 m 10, kiri MCI 90 m 13

|Set|Predictor|n|Spearman (95% CI)|MAE contact|MAE all|
|---|---|---:|---|---:|---:|
|common set|constant|10|—|1.81|1.13|
|common set|elevation only|10|0.39 (-0.44 to 0.84)|1.85|1.06|
|common set|EarthEnv cloud 1 km|10|0.71 (0.19 to 1.00)|4.86|1.94|
|common set|kiri Sentinel-2 cloud 20 m|10|0.64 (0.04 to 0.92)|1.75|1.11|
|common set|kiri MCI 90 m|10|0.53 (-0.16 to 0.96)|1.90|1.14|
|earthenv own set|EarthEnv cloud 1 km|13|0.81 (0.43 to 0.98)|5.31|2.82|
|mci own set|kiri MCI 90 m|13|0.62 (0.09 to 0.91)|3.61|2.11|

## C_rh98

Sites 14; common set 11 (contact 4); available: EarthEnv cloud 1 km 14, kiri Sentinel-2 cloud 20 m 11, kiri MCI 90 m 14

|Set|Predictor|n|Spearman (95% CI)|MAE contact|MAE all|
|---|---|---:|---|---:|---:|
|common set|constant|11|—|11.63|9.24|
|common set|elevation only|11|0.56 (-0.11 to 0.85)|26.07|13.89|
|common set|EarthEnv cloud 1 km|11|0.65 (0.09 to 0.94)|10.96|8.01|
|common set|kiri Sentinel-2 cloud 20 m|11|0.19 (-0.51 to 0.84)|11.73|9.24|
|common set|kiri MCI 90 m|11|0.63 (0.09 to 0.90)|9.15|7.83|
|earthenv own set|EarthEnv cloud 1 km|14|0.71 (0.21 to 0.98)|8.47|7.42|
|mci own set|kiri MCI 90 m|14|0.67 (0.22 to 0.89)|6.83|6.94|

## D_fog_days_all_jma

Sites 156; common set 140 (contact 3); available: EarthEnv cloud 1 km 155, kiri Sentinel-2 cloud 20 m 140, kiri MCI 90 m 153

|Set|Predictor|n|Spearman (95% CI)|MAE contact|MAE all|
|---|---|---:|---|---:|---:|
|common set|constant|140|—|nan|nan|
|common set|elevation only|140|0.50 (0.36 to 0.62)|nan|nan|
|common set|EarthEnv cloud 1 km|140|0.08 (-0.09 to 0.26)|nan|nan|
|common set|kiri Sentinel-2 cloud 20 m|140|-0.10 (-0.26 to 0.08)|nan|nan|
|common set|kiri MCI 90 m|140|0.43 (0.27 to 0.57)|nan|nan|
|earthenv own set|EarthEnv cloud 1 km|155|0.01 (-0.16 to 0.19)|nan|nan|
|mci own set|kiri MCI 90 m|153|0.47 (0.33 to 0.60)|nan|nan|

EarthEnv source: figshare 10.6084/m9.figshare.1531955 (mean of MCD09_mean_01..12).

Run 50698206581, commit f71ed620805904344bac882512628448f75cca38.
