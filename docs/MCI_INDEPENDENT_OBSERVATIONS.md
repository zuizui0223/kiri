# MCI independent observations and source audit

Date: 2026-12-14 JST. Product branch: `product/mountain-immersion-v1`.
**A single-site transfer diagnostic, not a validated global MCI release.**

**Completed results:** [Independent observation results](MCI_INDEPENDENT_OBSERVATION_RESULTS.md).
All 21 Actions jobs passed. In the primary 2017 case the original calibrators
did not outperform raw ERA5 probability skill; the prespecified Alps 1995
exclusion sensitivity does not establish universal calibration gains.

## What was fixed before prediction

The exact [protocol](../config/mci_external_validation_protocol.json) has SHA256
`563ef8e3d9c95d0c6682b93a07fe5e39d4a56febb4e4819771a97042a656ff0a`.
It was fixed **after source/schema and label-support inspection**, and after
an outcome-free ERA5 support probe, but before sampled feature extraction or
any model score at this external site. It is not a preregistration before
viewing the published observation source.

The development panel, original protocol and candidate models remain the
archived versions from the completed four-year transfer experiment. Only
1995/2015 known, common-supported rows enter scaling, fitting and nested
training-region HGB selection. Archived 2005/2018 rows and all external labels
are excluded from fitting. The reference case uses 690 rows. A separately
declared source-regime sensitivity excludes 79 Alps 1995 rows, leaving 611.
The exclusion is motivated by the official-source audit described below, not
by performance on Zeppelin. Daily fog flags never replace hourly labels.

Candidates are raw height-interpolated CF, training prevalence,
height/season/daylight logistic calibration, thermodynamic logistic calibration
and the original shallow HGB candidates. The same physical-and-known-label
intersection is scored for all five. Primary evaluation is **2017**;
2015/2016/2018 and their pooled table are explicitly secondary diagnostics.
There is no final global refit or calibrated-map generation in this workflow.

## Actual Zeppelin source and observation support

The [Bolin v1 release](https://doi.org/10.17043/zeppelin-cloud-aerosol-1),
described by [Karlsson et al. (2021)](https://acp.copernicus.org/articles/21/8933/2021/),
was downloaded from its published URL and checked against fixed archive and
NetCDF SHA256 values. Its 83,755 nonoverlapping scans cover 8,651.35 hours,
45.02% of the interval from late November 2015 to early February 2018.
The release is selected observation support, not an all-calendar binary record.

The GCVI inlet's published altitude is 480 m. Horizontal coordinates are the
facility proxy 78.90715 N, 11.88668 E, not a surveyed optical sampling volume.
The approximate FM120 altitude of 475 m is inferred from its stated 5 m offset;
474 m is the facility-ground reference. No terrain-peak adjustment is made.
An outcome-free physical probe checks all three heights at 2017-01-01 00 UTC
with the same ERA5 model-surface and thermodynamic rules as the original model.

The source `cloud_flag` distinguishes GCVI/whole-air inlet operation, with a
visibility-triggered cloud criterion. The primary label accepts an author flag
only when its mean visibility agrees with the 1 km threshold and the scan
duration is 300–420 seconds. The strict sensitivity retains the same negatives
and restricts positives to scans with maximum visibility below 1 km. A failed
strict-positive condition becomes unknown, never clear air. Scan maxima are
summaries; original one-second valid-sample counts are unavailable.

FM120 particle-size data occur only in the source's cloud-positive scans.
Missing particle data in negative scans therefore do **not** constitute
measured zero droplets. Particle availability and measured temperature
strata are reporting fields, not training predictors or new truth labels.
The separate NIPR 10-minute FM120 concentration dataset is not an open substitute: its advertised embargo
and application requirement were respected; no request or bypass was made.

The original fixed calendar supplies 1,536 target slots across 2015–2018.
Nearest source midpoint within 10 minutes is chosen using time and row identity
alone. Ties use the earlier midpoint. Unknown outcomes never trigger a search
for another scan. Coverage retains all targets, including unmatched and
outside-release slots; extraction uses only actual matched observations.

| Year | Calendar slots | Within release | Matched scans | Positive scans |
|---|---:|---:|---:|---:|
| 2015 | 384 | 32 | 0 | 0 |
| 2016 | 384 | 384 | 167 | 52 |
| **2017, primary** | **384** | **384** | **197** | **31** |
| 2018 | 384 | 40 | 23 | 7 |
| Total | 1,536 | 840 | 387 | 90 |

The 453 unmatched slots within the release and 696 outside it are not negatives.
The three source scans that fail strict-positive screening are not selected
by this fixed calendar, so primary and strict targets coincide in these 387
matched scans. These counts are acquisition facts, not model results.

Metrics include Brier score, log loss, ROC AUC, average precision and sampled
station-month-diel frequency MAE, with day/night and measured-temperature
strata. Whole UTC sampled days are resampled 2,000 times for paired Brier
intervals, retaining the actual number of records in each drawn day; fewer
than 10 days receives no interval. This quantifies variability on sampled
support at one site, not uncertainty across mountains or missing calendar time.

## Swiss observation-source audit

The [MeteoSwiss A8 source](https://opendatadocs.meteoswiss.ch/a-data-groundbased/a8-meteorological-visual-observations)
publishes daily, monthly and yearly aggregates. The acquired `w5p002d0`
indicator denotes fog observed at least once during the source day. It contains
neither individual hourly observation times nor fog duration. Source: MeteoSwiss.

The [audit](mci_source_audit/README.md) retains every day in 1995/2005/2015/2018
for Jungfraujoch and Saentis, verifies station identities and both acquisition
ledgers, and compares ascertainment without converting a daily flag into
hourly truth. Official 1995 totals are 284 fog days at Jungfraujoch and 289
at Saentis. The NOAA-derived archive contains no positive reports in those
station-years. Most reports are unknown: 2,595/2,789 and 2,328/2,790 respectively.
No day in the full eight station-year comparison has all eight routine slots
known. Thus zero recovered positives cannot be interpreted as absence of fog,
but the daily discrepancy is not an hourly false-negative rate.

The Saentis fog inventory ends on 2017-12-30. Its 2018 daily fog values are
unknown even when other station variables continue; the audit retains them
as unknown. Current station metadata do not resolve historical sensor-coordinate
epochs and never overwrite the original atmospheric-query coordinates.

## External-product acquisition

[Frozen point acquisition](mci_external_baselines/README.md) succeeded for all
60 rasters and all 1,020 station values: 12 author-archived MODIS monthly
climatology layers and 48 CHELSA `clt` monthly layers for 1995/2005/2015/2018,
at 17 unchanged stations. Source URLs, grid/units, range reads and byte/ETag
evidence are recorded. The cloud `clt` layer is 1.5 arcmin, approximately 3 km,
not the usual 30 arcsec CHELSA grid; see [Brun et al. (2022), section 2.2](https://essd.copernicus.org/articles/14/5573/2022/).

The MODIS archive's paper/API dates and TIFF-description dates differ;
that discrepancy is recorded, not silently resolved. Neither a historical
monthly climatology nor monthly column cloud cover is an hourly point-contact
probability. Point acquisition is complete; a defensible time/target-matched
benchmark must be specified separately. No superiority claim follows from
these downloaded values.

## Reproduction

The workflow [.github/workflows/mci-independent.yml](../.github/workflows/mci-independent.yml)
performs source acquisition, fixed sampling, a physical-support gate, actual
GLO-90 terrain extraction, 16 ERA5 shards and frozen-model evaluation. Separate
jobs reproduce the Swiss source audit and external-product extraction.
Original model dependencies are constrained to the archived CI environment;
HDF5 readers are added for the published NetCDF source. Provenance, complete
coverage, predictions, metrics and environment are archived as Actions artifacts.

Scientific boundaries remain explicit: one Arctic mountain site, selected
visibility/inlet-state observations, unresolved source selection, facility
coordinate proxy, no forest-canopy validation, no full-calendar climate normal,
and `release_ready=false`.
