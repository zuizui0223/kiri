# ML-v0.27 — dense observation targets for site-exposure learning

## V0.26 completed

Run 49085717076 succeeded (artifact 16663329023).
2024 calibration: 4556 complete known reports / 68 fog /354
sites (at least five per site). On the fixed 2017 target,
matched geometry/local-thermo half-shrunk original AUC .912537,
BSS .089657, reference RMSE .015944. Equal-report log-loss
calibration RMSE .016034, equal-site log loss .015989, site-mean
calibration .015597, BSS .096001, identical event AUC.
Original-to-site-mean MSE gain .000010915, zone interval
[-.000002967,.000031330]. Native geometry half-shrunk RMSE
.013174 -> .014937 for site-mean optimization; no consistent
improvement. Unshrunk local-thermo calibration improves Brier
but reference MSE gain interval crosses zero. This rejects
neither all site objectives nor the value of local weather;
the calibration site outcomes were sparse report rates.

## V0.27 new target, unchanged event learners

Stop tuning on the 2017 test cohort. Use the V0.20 frozen
site predictors and original 2019/2018/2016 metadata only.
Download full-year NOAA ISD reports for 520 source sites first.
Compute nighttime reference frequencies on all days outside
each original 48-day weather sampling calendar. Require exact
replay of the original sparse station/hour labels and strict
.001-degree/10m geometry matching; the 2019 source also replays
original geographic filters. Respect the leap-year 2016 lattice.
Retain acquisition failures in the fixed denominator; no site
replacement. Dense gate >=70% available reference labels and
>=10 months with >=50% coverage. Weather support >=80%.
Source matched sparse vs dense target fits use the identical
source sites (also >=30 matched sparse observations).
Require >=80% archive replay, >=30 eligible sites, >=5 zones,
>=5 positive sites for each source target type.

Freeze source ridge alpha10 on square-root rate, with original
V0.20 feature sets: rich climate, +signed static offset,
+half-surface, +half-calibrated signed offset, +half-static
geometry, +half-full vertical score. Fit each feature set twice:
old sparse observed target and disjoint dense observed target,
same source sites. Freeze all-source and exclude-target-zone
models before acquiring any new target-year reference labels.
If source gate fails, stop; no threshold relaxation. Otherwise
acquire fixed 357-site 2018 and 288-site 2016 station-year
references. All source/target station IDs and blocks disjoint.
Primary comparison dense-trained versus sparse-trained for
rich+static geometry and rich+full; also fixed incremental
score contrasts. Evaluate both target years, with same weather
and dense-reference eligibility, zone bootstrap MSE gains,
missing-report bounds and identifiable pair ordering. No
retraining of event learners, new ERA5 retrieval, target-year
fit, or variant selection. Previously used sparse weather and
labels do not make the whole target years untouched; new
outcome is disjoint dense observed reference, conditional on
routine report availability. Neither annual physical fog nor
biological covariate release follows from a positive result.

## Source acquisition checkpoint (run 49086785560)

The original V0.20 metadata, feature and sparse-label identity checks passed:
2019 520 sites / 45019 night slots / 16570 known /155 fog;
2018 357 /30960 /13908 /205; 2016 288 /25250 /10891 /98.
All four 2019 annual-report shards completed with exact sparse-label replay:
130/130 stations in each shard, dense reference gate counts 24, 22, 26, 21
(total 93/520, 17.9%). These are reference-coverage-eligible sites BEFORE
intersecting weather support and >=30 matched sparse labels; do not call them
the final calibration sample. No new sites, relaxed gates or target-model
selection. The frozen fit and target-year evaluation are not yet verified.
This low coverage eligibility also limits geographic/population generalization.
