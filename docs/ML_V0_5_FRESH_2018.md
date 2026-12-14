# ML-v0.5 — 2018 new-year/new-geography frozen validation

V0.2 and V0.3 showed that better pooled discrimination does not guarantee
stable probabilities or site exposure. V0.4 uses 2024 calibration-only
context weights. It is running at specification time (49047380313);
no V0.4 external result is used to select this test design.

## Primary comparison

Freeze the V0.48 models (49044492743, artifact 16646507445) and V0.4
weights (49047380313, exact artifact). Primary: augmented night
XGB-offset context mixture versus its common-weight mixture on all
matched supported 2018 station reports. Secondary: pure ML, pure
physical, equal mixture, alternative learners, high elevations.
If a gate or its primary data support is absent, report blocked;
no selection of another primary contrast. Use 2024 reference prevalence,
paired AUC/Brier differences, separate site/date/block resampling, and
station-level Brier decomposition. No tuning, refit or recalibration on
2018.

## Sampling and label independence

2018 historical NOAA ISD data, outside original regional rectangle.
Exclude prior station IDs and 2-degree blocks in the six 2024/2020/2023/
2019 surface collocation tables plus downloaded major probability
panel plans (including 2022 and 2021). Recover block locations for
prior station IDs from station history where available. This is
independence relative to listed main surface probability studies,
not a claim that no other project has inspected 2018.

Choose stations using metadata only: at most one station per 2-degree
block, prioritizing >=1500m, then 500–1499m, then <500m; fixed hash
within band. Cap eight sites per 30x60-degree zone/elevation band.
No replacement for missing data or low fog prevalence. Require at least
100 sites and 12 zones before downloads. Fixed 192 calendar slots
(1/8/15/22 each month at 00/06/12/18 UTC); restrict to nominal night
solar elevation <=-5 degrees at planned station geometry.

Weather queries use every planned night slot, regardless of whether
a weather report exists. Use original ERA5 18-level and surface
predictors, no new cloud or fine-height interpolation. The placeholder
fog column remains unknown during profile/surface acquisition. Compute
base predictions and frozen mixture on the weather-supported rows
before reading observation labels. Join actual routine ISD visibility
and weather-code labels on station/slot; require nominal/report night,
latitude/longitude within .001 degree and elevation within 10m.
Unknown/missing/mismatched reports stay unknown. Preserve all calendar
denominators. Require >=80% matched weather support and original >=30
positive/negative rows, >=5 positive sites/days for confirmatory
comparisons. The same gates apply to elevation sensitivities.

## Exposure

For every candidate report planned, available and supported slots,
site-mean scores, missingness bounds, and site rank diagnostics on
the common full calendar. These are sampled-night expected visibility
fog scores, not annual hours or calibrated liquid occupancy. High
elevation weather stations do not independently validate mountain
slopes or 90m grid estimates. Same-time ERA5 reanalysis is not
prospective forecasting. No ecology covariate release.
