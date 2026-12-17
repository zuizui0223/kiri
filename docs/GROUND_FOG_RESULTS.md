# Ground fog test of MCI adjustments

[Protocol](GROUND_FOG.md) · [NOAA reports](https://github.com/zuizui0223/kiri/actions/runs/50025262686) · [ERA5 profiles](https://github.com/zuizui0223/kiri/actions/runs/50025633343) · [Validation](https://github.com/zuizui0223/kiri/actions/runs/50026307816) · [Numbers](evidence/ground_fog.json)

At each station-year median location, sample GLO-90 height and use [MCI core](https://github.com/zuizui0223/kiri/blob/0ece1c66894d3b4bd7800271482005c5df487b22/kiri/mci.py) with ERA5 L88–137, 50 m vertical interpolation and four horizontal corners. Below the lowest level use its value per core. At 84.7% of weighted corners the lower interpolation node used the lowest value. This limits terrain interpretation. Recomputed index for 2023–24 at 12 UTC on four MCI dates/month plus 09 and 18 on the first two, not the 30-year released climatology. Four boxes in the Appalachians. NOAA ISD FM-12/15 within 20 minutes, QC visibility <1 km and compatible fog code for positive, exclude ambiguous cases per global_visibility. Retained 46 stations, 92 station-years and 448 positive reports among 8,324. Not independent fog episodes. One of the 48 available stations fell outside full positive-weight corner coverage, one lacked matched primary reports.

Nearest GOES grid point (within 4 km), multiscale relief and variability at 2/5/10/20 km from CLOUD_FUSION inputs, and two surrounding cloud features from 164 prior-year (2022) scans. Train regularized logistic calibration on the opposite year and three other boxes. Base uses MCI and square root, month cosine and indicators for UTC hours. MCI-only omits time covariates. Ground corrections add terrain and/or satellite variables. CNN and ridge features are previously held-out annual satellite detection anomalies, not ground-trained image networks. Direct transfer adds their fraction-scale anomaly to raw MCI, clipped to [0,1]. The index is uncalibrated. Ground model performance is exploratory, not a product update.

| Model | AUC | AP | Site-year Spearman | Brier | Site-year MAE pp |
|---|---:|---:|---:|---:|---:|
| mci | 0.74574 | 0.16667 | 0.27935 | – | – |
| height | 0.74461 | 0.16508 | 0.27704 | – | – |
| cnnscore | 0.73161 | 0.18535 | 0.28179 | – | – |
| linscore | 0.73181 | 0.19097 | 0.27599 | – | – |
| mci_only | 0.66884 | 0.13401 | -0.08364 | 0.04900 | 4.57977 |
| base | 0.71897 | 0.13765 | -0.10763 | 0.04893 | 4.52510 |
| terrain | 0.76293 | 0.27003 | 0.17486 | 0.04501 | 3.68195 |
| satellite | 0.74594 | 0.16822 | 0.18219 | 0.04802 | 4.17063 |
| joint | 0.74962 | 0.23549 | 0.16945 | 0.04614 | 3.87089 |
| cnn | 0.62234 | 0.11397 | -0.27372 | 0.05060 | 5.13649 |
| ridge | 0.61523 | 0.11471 | -0.21512 | 0.05039 | 4.95280 |
| joint_no_MCI | 0.60702 | 0.09517 | 0.06403 | 0.05026 | 4.32165 |

Joint vs base MAE reduction 0.654 pp, station bootstrap interval −0.052 to 1.516, 27/46 stations improved. Removing the largest beneficiary leaves 0.353 pp. Terrain alone gained 0.843 pp, interval −0.040 to 2.210, only 0.287 pp after removing its largest beneficiary. Adding satellite to terrain increased MAE by 0.189 pp (10,000 draws, change −0.214 to +0.803). Intervals condition on fitted predictions and do not cover all regional uncertainty.

Sensitivity with 95,718 labelled reports across all dates at the same hours, weighted to each station-year's sampled hour mix, gives base/terrain/joint MAE 4.130/3.085/3.324 pp and rank correlation −0.121/0.312/0.382. This overlaps the primary reports, not an independent test. Joint does not reliably outperform terrain alone. Do not deploy.

JSON vectors give AUC, AP and station-year rho. Calibrated models append Brier, MAE pp, reduction vs base, 5000 station-bootstrap limits, fold wins and fold count. Counts are reports, fog positives, stations, stations with positives and weighted below fraction. Diagnostics vectors give gain, 10000-draw limits, station wins, maximum gain, gain excluding that station and gains omitting each region from scoring. Calendar pairs are MAE and rho.
