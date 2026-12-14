# Brocken external cloud products and secondary comparison

## Result and scope

All **24 fixed raster files** were read successfully at the previously selected
Brocken coordinate: 12 EarthEnv monthly climatology layers and 12 exact-2020
CHELSA monthly cloud-fraction layers. All points are valid. These are column-cloud
products, not observations of ground or canopy immersion.

A separately registered secondary diagnostic then placed their unchanged
monthly fractions beside the completed primary model predictions. It retained
all **306 primary rows**, used the primary intersection across all 20 model
predictions, and reproduced **18 original-model metric rows** within absolute
tolerance 1e-12. No model was fitted or recalibrated. The complete results contain
30 metric rows and 60 paired Brier comparisons, with no selected winner.

This comparison was added **after the primary registration and the 24 raster
values had been acquired, but before root or this agent received or examined the
DWD prediction scores**. Earlier DWD source records had been inspected during
source auditing. It is a secondary diagnostic, not part of the original primary
comparison and not a pre-observation registration. The frozen
[secondary comparison protocol](secondary_comparison_protocol.json) records
this timing and all candidate choices.

## Exact products and time support

| Product | Source period | Native grid | What is measured or modeled |
|---|---|---|---|
| Wilson & Jetz MODIS cloud climatology, author Figshare v1 | Publisher says 2000–2014; embedded TIFF says 2000–2013; conflict retained | 30 arcsec, 21,600 × 43,200 | Daytime satellite column-cloud detection frequency, around the Terra/Aqua overpasses |
| CHELSA-monthly `clt` V2.1, current EnviDat 686 distribution | Exact monthly files for January–December 2020 | 0.02499999°, approximately 1.5 arcmin, 7,201 × 14,401 | ERA5-driven total-column cloud area fraction, monthly aggregate |

EarthEnv is outside 2020 under either period definition. It is not a nocturnal
observation. Assigning its monthly number to both day and night rows below is
an explicit static-proxy mismatch diagnostic. CHELSA matches the year and
calendar month and includes all hours in the monthly aggregate, but supplies no
hourly state or separate daytime/nighttime value. Neither source's target
matches the low-visibility or fog-proxy target.

The old CHELSA-BIOCLIM+ distribution, DOI 10.16904/envidat.332, documents
1980–2018; its public legacy `clt` bucket contains 1979–2019 and has no 2020
file. No earlier year was substituted. The current official
[CHELSA-monthly page](https://www.chelsa-climate.org/datasets/chelsa_monthly)
links to a different public bucket, `os.unil.cloud.switch.ch/chelsa02`, and cites
**DOI 10.16904/envidat.686**. Its complete `clt` listing contains all 12 exact
2020 objects. Those objects have 2025-09-05 modification dates. They are recorded
as this newer distribution, not silently identified with the legacy files.

All twelve downloaded TIFF headers independently confirm `datetime=2020-MM-15`,
`variable=clt`, `version=2.1`, `forcing=ERA5`, `product=model-output`, units of
percent and a scale of 0.01. Their actual native grid is **1.5 arcmin, not the
generic kilometre-scale wording used for the collection**. Stored integer
values are multiplied by 0.01 to give percent, or divided by 10,000 to give a
fraction. The first metadata-only header probe was saved before any point value
was read.

Primary references and archived metadata:

- [EarthEnv author Figshare v1 metadata](https://api.figshare.com/v2/articles/1531955/versions/1), DOI 10.6084/m9.figshare.1531955.v1
- [Wilson & Jetz paper](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.1002415)
- [Current CHELSA-monthly official dataset page](https://www.chelsa-climate.org/datasets/chelsa_monthly), DOI 10.16904/envidat.686
- [Current complete CHELSA `clt` listing](https://os.unil.cloud.switch.ch/chelsa02/?prefix=chelsa/global/monthly/clt/&max-keys=1000)
- [Original CHELSA-BIOCLIM+ paper](https://essd.copernicus.org/articles/14/5573/2022/)
- [Fixed source selection](source_selection.json), [full catalog](source_catalog.json), and [metadata snapshots](metadata/)

## Fixed point and acquired values

The station input is `DWD_00722`, Harz, **51.7986° N, 10.6183° E**. The input
file retains the primary instrument altitude 1157.68 m for provenance, but these
two-dimensional column products do not query that elevation. Each extraction
uses the containing native cell, with no interpolation, elevation relocation or
choice among neighboring cells.

| Product | Native row / column | Native cell center |
|---|---|---|
| EarthEnv | 4584 / 22874 | 51.7958333333° N, 10.6208333333° E |
| CHELSA | 1528 / 7625 | 51.7874432850° N, 10.6125677550° E |

The following numbers are column-cloud percentages. They are not monthly MCI
percentages and are not estimates of a 1991–2020 immersion climatology.

| Month | EarthEnv historical daytime climatology, % | CHELSA 2020 monthly `clt`, % |
|---|---:|---:|
| January | 84.92 | 58.49 |
| February | 84.38 | 70.51 |
| March | 76.42 | 43.95 |
| April | 76.43 | 25.37 |
| May | 76.90 | 43.38 |
| June | 77.03 | 46.67 |
| July | 75.95 | 40.74 |
| August | 73.88 | 44.47 |
| September | 72.58 | 40.58 |
| October | 78.13 | 62.37 |
| November | 81.35 | 50.86 |
| December | 83.20 | 70.41 |

The original [station_points.csv](station_points.csv) preserves full precision,
native-cell indices and coordinates. The
[period and resolution ledger](period_resolution_ledger.csv) records the
different support of every source/month. The point-table SHA256 is:

```text
b1bc9dd0269020f19dbc16d8489b2e7d1418392f90b9e71bd9ee9c75f7bbd505
```

## Secondary diagnostic on identical support

The five candidates were fixed in advance of DWD score inspection: raw ERA5
cloud fraction; the reference thermo logistic model trained with the original
confirmed-fog endpoint; the reference thermo logistic model trained with the
expanded measured-low-visibility endpoint; unchanged EarthEnv; and unchanged
CHELSA 2020. Only the reference training case is included. Both DWD targets,
all/day/night strata and every unordered pair among the five candidates are
reported. The primary model protocol and its 1995/2015 training sets are unchanged.

The comparator verifies all four primary endpoint/case panels and recomputes
their joint 20-prediction support before using the already saved mask. It
requires identical keys, original labels, times, coordinates and source-support
fields across panels. Any absent monthly proxy would fail the comparison
instead of reducing the sample for that candidate. In this run all proxy values
exist, so the support is unchanged.

### Low visibility: 306 hours on 46 sampled UTC days

The observed sampled low-visibility fraction is **102/306 = 33.333%**. Bias and
month/diel MAE below are percentage points. Month/diel MAE equally weights the
nonempty station/month/day-or-night bins, matching the primary evaluator.

| Fixed candidate | Brier | ROC AUC | Mean probability or assigned fraction, % | Bias, pp | Month/diel MAE, pp |
|---|---:|---:|---:|---:|---:|
| Raw ERA5 CF | 0.162441 | 0.935121 | 14.990 | −18.344 | 20.083 |
| Original fog thermo | 0.178417 | 0.934160 | 13.105 | −20.229 | 22.835 |
| Expanded visibility thermo | 0.184698 | 0.925942 | 12.476 | −20.858 | 23.267 |
| EarthEnv monthly static proxy | 0.411986 | 0.689158 | 78.137 | +44.804 | 44.273 |
| CHELSA 2020 monthly static proxy | 0.207758 | 0.733708 | 48.568 | +15.235 | 20.455 |

For the Brier difference defined as proxy minus raw ERA5, EarthEnv gives
**+0.249545 [0.137659, 0.358784]**, and CHELSA gives
**+0.045317 [−0.013979, 0.098425]**. The intervals resample whole nominal UTC
sampled days, with 2,000 replicates, seed 20261214 and the same row-weighted ratio
as the primary analysis. They are exploratory within-site intervals. They do
not cover temporal dependence beyond one day or uncertainty across mountain
regions.

### Confirmed-fog proxy: 119 known hours on 32 sampled UTC days

The more selective weather-code target has **70/119 = 58.824%** positives. The
remaining 187 labels are unknown, not negative, and remain present in the full
306-row prediction ledger.

| Fixed candidate | Brier | ROC AUC | Mean probability or assigned fraction, % | Bias, pp | Month/diel MAE, pp |
|---|---:|---:|---:|---:|---:|
| Raw ERA5 CF | 0.295859 | 0.851312 | 25.791 | −33.032 | 34.966 |
| Original fog thermo | 0.316703 | 0.844606 | 21.383 | −37.440 | 38.826 |
| Expanded visibility thermo | 0.346096 | 0.807580 | 19.712 | −39.112 | 40.315 |
| EarthEnv monthly static proxy | 0.278807 | 0.594023 | 79.219 | +20.396 | 32.279 |
| CHELSA 2020 monthly static proxy | 0.233985 | 0.582653 | 52.471 | −6.353 | 27.069 |

CHELSA minus raw ERA5 is **−0.061874 [−0.147465, 0.014465]** on this subset.
The ranking of squared error changes with the target and reporting support,
while the monthly proxies have lower discrimination here. A monthly fraction
closer to a selected subset's prevalence can have lower Brier error without
locating the individual hours of fog. The product AUC values represent only
ranking among monthly values; they do not demonstrate within-month hourly
discrimination. These results do not establish global MCI superiority or a
calibrated cloud-immersion probability.

All day/night rows and all paired differences are retained in
[comparison/metrics.csv](comparison/metrics.csv) and
[comparison/paired_metrics.csv](comparison/paired_metrics.csv).
[comparison/coverage.csv](comparison/coverage.csv) records support explicitly.
In particular, EarthEnv night scores are labeled by the protocol as a
historical-daytime static-proxy diagnostic; they are not validation against a
nighttime satellite product.

## Reproduction and tests

Source extraction uses the existing implementation without changing it:

```bash
python -m scripts.mci_external_baselines extract \
  --catalog docs/mci_dwd_baselines/source_catalog.json \
  --out results/mci_dwd_baselines/extract --workers 3
```

The source catalog fixes all URLs, object sizes, ETags or publisher hashes,
native grid and scaling. HTTP range requests preserve attempt ledgers. HTTP
401/403 are not retried or bypassed. Full global raster files were not locally
hashed or redistributed; the acquisition receipt explicitly distinguishes
verified header ranges from full-file verification.

The comparison consumes only completed prediction and source artifacts:

```bash
python docs/mci_dwd_baselines/compare.py \
  --predictions results/mci_dwd_transfer_ci/evaluation/predictions.csv.gz \
  --primary-summary results/mci_dwd_transfer_ci/evaluation/summary.json \
  --primary-metrics results/mci_dwd_transfer_ci/evaluation/metrics.csv \
  --out results/mci_dwd_baselines/comparison
python -m unittest tests.test_mci_brocken_baselines -v
```

Seven tests pass. They check preservation of unknown labels and the global
20-prediction mask, duplicate or mutated source rows, incomplete/cropped primary
populations, absent or incorrectly scaled product values, wrong-year
substitution, whole-day bootstrap with unequal numbers of rows per day,
single-class AUC handling, and equal month/diel-bin weighting.

[comparison/summary.json](comparison/summary.json) binds the primary predictions,
primary summary and metrics, source catalog, point table, source receipt,
secondary protocol, comparison code and output tables by SHA256. The primary
prediction artifact is from GitHub Actions run **49312493131**, commit
**68bcc3286a604e430288bd4a1a743dbda403d177**. The primary prediction file SHA256 is:

```text
66dc0401bd6f13867da9cdec770d77c0e24b26e64a6b26ff1309c2dae1f2970c
```

The secondary protocol SHA256 is:

```text
78ee8ffbf1077d43ba0057b8af8036f0e9eb52ff7beaa85389ee8d8bede81842
```

CHELSA's current official page states CC0 1.0. The inherited EarthEnv catalog
records the website's CC BY-NC 4.0 statement and the author Figshare v1's null
license fields. The source identities and that metadata distinction are
preserved; no full raster redistribution or license reinterpretation is made.
