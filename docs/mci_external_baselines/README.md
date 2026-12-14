# External cloud-product acquisition for MCI

This stage supplies actual published EarthEnv/MODIS and CHELSA cloud-cover
values at the **same 17 frozen station coordinates** used by the existing
transfer experiment. It does not fit a model, access station labels, calculate
validation scores, or certify MCI for release. The already examined 1995/2015
development and 2005/2018 transfer outcomes do not become new untouched test
data when another comparator is added.

## Frozen sources

| Comparator | Exact selected source | Native grid | Time support | Quantity |
| --- | --- | --- | --- | --- |
| EarthEnv/MODIS | Wilson & Jetz author archive, Figshare article 1531955, version 1, `MCD09_mean_01.tif` through `MCD09_mean_12.tif` | 30 arcsec, 43,200 × 21,600 | Monthly daytime climatology; paper input archive February 2000–March 2014 | Column cloud detection frequency at Terra/Aqua daytime overpasses |
| CHELSA-BIOCLIM+ | EnviDat DOI 10.16904/envidat.332, legacy `chelsav2/GLOBAL/monthly/clt/`, `CHELSA_clt_MM_YYYY_V.2.1.tif` | **1.5 arcmin**, 14,401 × 7,201; approximately 3 km at the equator | Exact monthly means for 1995, 2005, 2015 and 2018, all 12 months | Whole-column cloud area fraction, all-hour monthly aggregate |

The specific CHELSA paper subsection on cloud area fraction states that `clt`
was deliberately downscaled to **1.5 arcmin**, unlike the generic 30 arcsec
description of the other variables. This is confirmed by both the legacy and
current TIFF grids. Calling CHELSA cloud cover a 1 km product would be incorrect;
the 1 km description does apply to its near-surface humidity product. `clt` is
the variable name, not `cfc`. CHELSA already uses orographic and wind information
in its cloud downscaling, so those predictors alone do not establish novelty
for MCI. Its definition still differs from ground immersion.

The original paper explicitly identifies its author-published Figshare archive
as a data location. The normal EarthEnv page and current raster endpoint
returned HTTP 403 during acquisition; no challenge bypass was attempted. The
selected Figshare files are therefore identified by their own stable file IDs,
publisher MD5 checksums, and version, without claiming byte identity with the
current `MODCF_monthlymean_*` files. The Figshare description calls the period
2000–2014, while its TIFF description says 2000–2013. **This period metadata
conflict remains recorded**, not silently resolved. Terra and Aqua nominal
daytime passes are approximately 10:30 and 13:30 local time; they are not a
continuous daytime or night-time observation series.

Both integer formats use stored value divided by 100 for percent, or divided
by 10,000 for a 0–1 fraction. The CHELSA TIFF already declares a band scale of
0.01; the Figshare TIFF declares 1.0 and relies on the author's external scaling
description. The extractor applies the physical conversion once. Nodata 65,535
is retained as missing; zero is a valid cloud fraction. Unexpected scales,
offsets, registrations, dimensions, units encoding, and out-of-range stored
values stop the affected acquisition instead of being clipped or guessed.

### Primary references

- Wilson & Jetz (2016), [Remotely Sensed High-Resolution Global Cloud Dynamics for Predicting Ecosystem and Biodiversity Distributions](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.1002415), especially the data availability statement and cloud-frequency methods.
- Wilson, [MODIS Cloud Climatology, Figshare v1](https://doi.org/10.6084/m9.figshare.1531955.v1), with [versioned machine-readable metadata](https://api.figshare.com/v2/articles/1531955/versions/1).
- Brun et al. (2022), [Global climate-related predictors at kilometer resolution for the past and future](https://essd.copernicus.org/articles/14/5573/2022/), specifically the cloud-area-fraction subsection and data availability.
- [CHELSA-BIOCLIM+ original EnviDat record](https://doi.org/10.16904/envidat.332), with its public bucket resource and technical specification; [machine-readable metadata](https://www.envidat.ch/api/3/action/package_show?id=bioclim_plus).

## What can actually be compared

**CHELSA can be matched to station, year and month** for every frozen year. It
cannot be matched to an individual observation hour or a day/night category.
Monthly summaries of MCI predictions and observations must use the same
explicitly stated station/month support. Existing ascertainable fog reports
represent a selected observation subset, not an unbiased all-hour monthly
immersion denominator. Comparing that subset's frequency directly to monthly
CHELSA cloud cover is a labeled *proxy comparison*, not evidence that CHELSA
incorrectly estimates its own quantity.

**EarthEnv cannot provide a genuinely period-matched climatology from the four
existing sample years.** Of those years, only 2005 falls within either reported
source period. A comparison restricted to 2005 remains an overlap-year
diagnostic against a multi-year climatology. Only observations near the
satellite daytime passes could support an overpass-time diagnostic; an arbitrary
daytime category is still temporally broader. Do not assign these monthly
climatological values to night-time rows as if they were night-time
observations, label 2018 contemporaneous, infer a trend from them, or call them
independent validation if they have also entered model fitting.

For an honest assessment of prediction of the **same fog/immersion target**,
the external products may instead be defined in a new protocol as fixed
predictor sources, with any mapping to station fog labels fitted using training
regions and years only and evaluated on an identical held-out support. That
would compare predictive systems with different input information, not the
products' native measurement accuracies. The current acquisition has no such
fitting or evaluation step. A new claim of independent generalization requires
new suitable validation data because existing test outcomes have been exposed.

## Reproduction

The exact source choice, file IDs, public object paths, source sizes, ETags or
publisher MD5 values, frozen station coordinates and their source-file SHA-256
are in `source_catalog.json`. Source selection was frozen before the complete
point extraction and without inspecting any model outcomes. The small initial
TIFF probes were used only to establish grid and unit conventions.

From the repository root:

```bash
python -m unittest tests.test_mci_external_baselines -v
python scripts/mci_external_baselines.py extract \
  --catalog docs/mci_external_baselines/source_catalog.json \
  --out results/mci_external_baselines/extract --workers 3
```

Creating a separate source freeze uses the following command. The command
refuses to overwrite an existing catalog.

```bash
python scripts/mci_external_baselines.py freeze \
  --stations docs/mci_transfer/station_terrain.csv \
  --catalog results/mci_external_baselines/new_source_catalog.json \
  --years 1995 2005 2015 2018
```

For each raster the acquisition first requires HTTP 206 for a bounded 16 KiB
range, verifies the full object size and the frozen S3 ETag where supplied, and
then reads 1 × 1 native raster windows. It records the actual grid, band
metadata, TIFF tags, header hash, and native pixel centers. Neither full global
rasters nor new 90 m resampled files are created. The legacy TIFFs use strip
storage and should not be described as newly produced COGs. Up to four parallel
files are allowed; successful per-file checkpoints make retries resumable.

The HTTP range preflight retries only 429/500/502/503/504 responses, with at most
three attempts against the same frozen URL. Other responses, including 401 and
403, and transport or metadata-validation errors are not retried. Backoff is
1 then 2 seconds, extended to a valid `Retry-After` up to 30 seconds; a longer
requested cooldown stops the attempt instead of immediately retrying. Per-file
`cache/http_attempts/*.jsonl` ledgers append every preflight attempt, including
failures, and survive a later checkpoint-resuming invocation. Successful
preflight provenance and terminal failure records also retain their attempts.

`station_points.csv` has 17 rows per source file, including explicit missing
values if present. `cloud_fraction` is the converted 0–1 value. The EarthEnv
`year` field is empty by design; its `temporal_type` is `monthly_climatology`.
CHELSA uses `monthly_time_series` with an explicit year. Product time support is
included in each record to prevent an accidental unrestricted hourly join.

`acquisition_summary.json` records completeness, missing counts, point-table
SHA-256 and per-file provenance. Publisher file checksums are not represented
as locally verified full-raster checksums: only metadata, selected windows,
and a bounded initial range were downloaded. The frozen CHELSA record declares
CC0. The EarthEnv site declares CC BY-NC 4.0, while the author archive's license
fields are blank; the source license provenance remains explicit and the full
source rasters are not redistributed.

## Acquisition result

The completed run acquired all **1,020 native station-pixel values from 60
rasters**, with no missing or invalid sampled values:

| Source | Rasters sampled | Station values | Support |
| --- | ---: | ---: | --- |
| Author Figshare MODIS climatology | 12 | 204 | 17 stations × 12 climatological months |
| CHELSA-BIOCLIM+ clt | 48 | 816 | 17 stations × 12 months × 4 years |

The first attempt encountered two temporary HTTP 503 responses for July and
August 2018 CHELSA files. A checkpoint-resuming retry obtained both using the
same frozen URLs, ETags, coordinates, and scaling; no files or stations were
substituted. The first-attempt log remains under the intermediate extraction
directory. The supplied summary describes the complete final acquisition.

The compact deliverables are `station_points.csv` and
`acquisition_summary.json`. The latter confirms 60/60 successful source reads,
1,020/1,020 valid values, and zero remaining acquisition failures. The point
table SHA-256 is
`9d9267553f7f2de76d0a3cfbf315103e9e4d01659db404a3bb815b84332b48db`.
All nine acquisition unit tests pass, including scale conversion, native-cell
axis order, nodata, out-of-extent support, changed frozen coordinates, and HTTP
range/size/ETag validation, a 503 followed by success, no retry on 401/403, and
the three-attempt limit with server-requested cooldown.

No outcome comparison or model fitting was executed by this acquisition. Its
summary explicitly retains `evaluation_executed=false` and
`release_ready=false`; successful retrieval establishes availability of the
comparators, not superiority of MCI or the validity of its immersion frequency.
