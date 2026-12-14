# MCI thermodynamic regional and temporal transfer

This extends Phase C calibration; it is not a product release. Phase C results
at `0521495` remain development evidence. Issue #5 called this experiment
“Phase D”; this explicit name avoids confusing it with the original ecological
benchmark phase. `release_ready=false`.

## Frozen protocol

`config/mci_transfer_protocol.json` was written before acquiring additional
2005/2018 station records. Its unchanged SHA256 is
`c702053640a1f2ae97b7474c485621fbbe63d47bf8446528746e76004fb59171`.

| Purpose | Years | Geographic rule |
| --- | --- | --- |
| Development fitting and inner selection | 1995, 2015 | Exclude the outer test region |
| Primary transfer test | 2005, 2018 | Test region excluded from all fitting and tuning |
| Secondary temporal test | 2005, 2018 | All development regions; only previously supported station IDs |

2005 is an intermediate withheld year because 2015 is in development data.
Only 2018 is later than both development years. Report each year and their
pooled result; do not describe the combined test as prospective forecasting.
No additional-year outcomes determine predictors, hyperparameter grids,
station selection, geographic groupings or the sampling calendar.

The 20 identities in `docs/mci_phase_c/observation_plan.json` are reused with
`--frozen-plan`. Stations outside their archived metadata period stay in the
acquisition ledger and calendar coverage; they are not replaced by stations
with convenient records. Coordinates/heights from each report are preserved.
Changed coordinates receive separate terrain metadata versions, rather than
being overwritten by current station coordinates.

The fixed four days per month and eight UTC slots per day are retained.
Missing reports, unknown labels, unsupported atmospheric profiles and explicit
fog-negative labels are separate. This schedule cannot establish continuous
fog-event duration or the complete 1991–2020 normal.

## Physical quantities and support

Actual ARCO model-level fields supply T, specific humidity, cloud liquid and
ice, omega, cloud fraction and geopotential. Surface pressure comes from the
aligned surface dataset at the same timestamp. Variable names, units, chunks,
hybrid-coefficient hash and source validity metadata accompany extraction.

Full-level pressure is calculated from adjacent half levels:
`p_half=a+b*surface_pressure`; `p_full=mean(p_half_above,p_half_below)`.
Coefficients come from `GRIB_pv` in the actual fields and must agree across
variables, following the [ECMWF method](https://confluence.ecmwf.int/pages/viewpage.action?pageId=158636068).
No standard-atmosphere conversion from elevation is used.

T, q, condensate and omega are linear in height; pressure is log-linear.
All positive-weight horizontal corners contribute. RH over liquid water and
signed saturation deficit follow the [ECMWF Metview convention](https://confluence.ecmwf.int/pages/viewpage.action?pageId=228881853)
using interpolated T, q and p. Supersaturation is retained. This is water-phase
RH even below freezing, not archived mixed-phase pressure-level RH. Omega is
Pa/s, positive downward, not geometric vertical wind in m/s.

**Thermodynamic extrapolation below actual model ground is disallowed.**
If a station is below any positive-weight contributing ERA5 column's surface,
all thermal predictors are unsupported. The affected weight is recorded.
Between actual ground and the lowest level, flagged nearest-level substitution
is permitted. Missing corners are not renormalized; negative condensate is
missing rather than silently clipped to zero.

This changes the evaluation population from Phase C. Every candidate, including
raw CF and height controls, uses identical eligible training/test rows. Scores
from this experiment cannot be directly compared with Phase C's larger sample.

## Models and evaluation

Five locked candidates are compared: raw CF, training-only fog-label prevalence,
height/context logistic regression, thermal logistic regression, and shallow
histogram gradient boosting (HGB). Base inputs are CF logit, height above model
surface, month sine/cosine and nominal solar day/night. Six thermal inputs add
T, water-reference RH, signed saturation deficit, log-transformed liquid/ice
mass fractions, and omega. No observed station RH or station ID is a predictor.

Logistic models use C=1 and training-fold-only scaling. HGB uses 150 iterations,
learning rate 0.05, depth at most 3, minimum 20 rows/leaf, and four prespecified
leaf/L2 settings. Depth 3 limits the 15-leaf setting to at most 8 actual leaves.
Inner leave-one-training-region-out Brier score, equally weighted by region,
selects the setting. Early stopping and class balancing are disabled.

Each outer bundle trains only on known development labels, then scores the
held-out region in development and withheld years. No refit follows validation.
Unknown labels remain in prediction and ascertainment tables, not fitting or
scores. Insufficient class/geographic support explicitly skips learned models.
Raw/prevalence-only results cannot establish learned-model transfer.

Report Brier, log loss, ROC AUC, average precision, conditional station-month-diel
frequency MAE, bias, pairwise common-support differences, training ranges and
extrapolation. Regions receive equal weight. Single-class discrimination scores
are undefined. Fixed-seed resampling of entire region summaries supplies
exploratory paired intervals; few regions do not justify iid hourly precision.

Ascertainment is tabulated by station/year/month/day-night. Input-row bounds
include unknown labels but omit absent reports; upstream full-calendar
`coverage.csv` supplies those separate denominators. Missingness audits do not
recover unobserved all-hour truth.

## Terrain and station history

`terrain --halo` mosaics actual neighbouring native GLO-90 GeoTIFFs before
resampling the small 500 m-Gaussian/gradient window to a 3-arcsecond pixel-area grid.
Joining separately warped one-degree arrays leaves a false east/south nodata
seam because the native source is point registered. Native mosaicking avoids
that seam. Real missing tiles/nodata remain unsupported. URLs, georeferencing,
shape and byte hashes are recorded. Legacy single-tile processing remains
available to reproduce frozen Phase C.

See `MCI_OBSERVATION_SOURCE_AUDIT.md` for independent station-history evidence.
Current official coordinates alone do not establish historical locations.
No point is moved to a nearby DSM summit or chosen by prediction performance.

## Reproduce

`.github/workflows/mci-transfer.yml` tests, freezes the protocol hash before
acquisition, prepares terrain, probes eight real thermal timestamps, extracts
four years in 16 shards and evaluates models. Expensive frozen Phase C jobs
are now manual-only; push-triggered regression tests remain. After the first
four-year physical extraction, the expensive transfer acquisition/extraction is
also manual-only. No global product publication is triggered.

```sh
python -m scripts.mci_station_inventory --years 1995 2005 2015 2018 \
  --frozen-plan docs/mci_phase_c/observation_plan.json --out results/observations
python -m scripts.mci_station_features terrain \
  --observations results/observations/observations.csv --halo --out results/terrain
python -m scripts.mci_thermal_probe --out results/probe
python -m scripts.mci_station_features extract \
  --observations results/observations/observations.csv \
  --terrain results/terrain/terrain.csv --years 1995 2005 2015 2018 \
  --thermodynamics --shard 0 --nshards 16 --out results/features
# Complete shards 1 through 15 before combining.
python -m scripts.mci_station_features combine --root results/features \
  --nshards 16 --out results/panel
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m scripts.mci_transfer \
  --input results/panel/panel.csv.gz \
  --protocol config/mci_transfer_protocol.json --out results/transfer
```

### Source-defined weather-code correction

The original physical run is
[49274262057](https://github.com/zuizui0223/kiri/actions/runs/49274262057),
at commit `174248303f313f18b304958c1d060bf244a900a1`.
An audit against the [NOAA ISD format](https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf)
identified two decoder errors: code 99 was treated as missing even though both
MW and AW define it, and undefined gaps in the AW table were accepted as codes.
The corrected decoder validates each named table and the existing QC policy.
It does not reinterpret AW as MW or alter the fog-label thresholds.

`.github/workflows/mci-relabel.yml` reruns decoding of the original archived
station files and then the unchanged frozen evaluation. `scripts/mci_relabel_panel.py`
requires identical station/slot keys, source reports, timestamps, coordinates,
elevations and raw weather/visibility evidence. Only seven weather-derived
annotations can change. Every physical/context field token is copied verbatim
and checked again after serialization. A changed source report stops the replay.
Input hashes, row-level changes and label transitions are retained. The complete
protocol must match both original artifacts byte for byte; all routine reports
and the source-file ledger must also match outside the permitted annotations.
The replay installs the original run's archived dependency versions, separating
parser effects from changes in numerical libraries. The protocol and
hyperparameters remain unchanged; the corrected replay supersedes
the original label-dependent metrics, while retaining the original feature
provenance. `docs/mci_transfer/audit_results.py` independently reconstructs
support, training splits, metrics and complete-calendar coverage from saved CSVs.

## Interpretation limits

This evaluates ascertainable visibility/weather proxies, not unconditional
forest immersion. External direct series are wholly outside tuning/training.
The [USGS Luquillo release](https://doi.org/10.5066/P9UQCN4T) describes a relevant
camera-derived binary series; a catalog description is not an observation table.
Acquisition failures remain explicit.

Even favorable transfer scores would not establish 90 m effective skill, canopy
droplet interception, fog-water deposition, cloud-base-height trends or a
1991–2020 all-hour normal. These require additional independent evidence.

A future calibrated climatology must calculate probabilities for each supported
sampled time before temporal averaging. Applying a nonlinear hourly model to
the old mean-CF rasters would be a different, unvalidated calculation. The
station transfer code does not perform that global inference or map export.
