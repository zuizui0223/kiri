# MCI Phase C — observation audit and regional calibration pilot

**実行完了後の結果： [MCI_PHASE_C_RESULTS.md](MCI_PHASE_C_RESULTS.md)**


Protocol and observation-audit snapshot: **2026-12-14**. Product branch:
`product/mountain-immersion-v1`.

## 科学的な位置づけ

**較正試験を進める段階です。絶対的な雲中時間割合を公開する条件は、まだ満たしていません。**

今回確かめるのは、ERA5の雲量を観測所の標高に合わせ、地形と風の情報を加えると、
学習に使わなかった山域での霧の記録をどれだけ説明できるかです。現在の教師データは、
視程と現在天気から判定できた定時観測の霧指標です。樹冠が雲に包まれた時間を直接測った
データではありません。

1995年と2015年の観測を取得し、7山域・17観測所から50,156件の定時記録を得ました。
このうち38,756件、**77.3%は霧の有無を判定できませんでした**。この割合の分母は受信した
定時記録です。予定した時刻に記録そのものがない場合は、別に集計しています。
判定不能な記録を「霧なし」に置き換えず、判定できた記録に対する予測性能として評価します。

本段階で得るモデルは開発用です。30年平年値、90 mでの実効的な気象解像度、全球での
絶対MCI、既存製品に対する優越性は、まだ検証済みの成果として扱いません。

## 1. What has been completed, and what is a protocol

| Component | Status documented here |
|---|---|
| Metadata-based station selection and full-record acquisition for 1995 and 2015 | Executed; counts below come from the observation audit |
| Routine-report selection, three-state fog labels, calendar coverage and source ledger | Executed |
| Station terrain inventory | Executed for 17 stations; 16 have supported terrain gradients |
| ERA5 height/cloud/wind collocation and shard completeness checks | Implemented; no successful execution or atmospheric result is asserted by this document |
| Regional held-out logistic comparisons and separate final-model serialization | Implemented and checked with synthetic tests; no observed-data skill score is asserted here |
| Calibrated global maps, climate normals, temporal change or ecological validation | Outside this completed observation audit |

A versioned copy of the compact observation and terrain audit is in
[`docs/mci_phase_c/`](mci_phase_c/). The full observation files are retained by
the Actions observation artifact.

The observed-data sources for this snapshot are
`results/mci_calibration/observations/summary.json`, `observations.csv`,
`coverage.csv`, `selected_stations.csv`, `download_ledger.csv`,
`label_reason_counts.csv`, and `plan.json`. They are run outputs, not substitutes
for a successful ERA5 feature or cross-validation manifest.

The observation counts below cover the full requested years on a three-hour
report grid. The atmospheric feature pilot subsequently selects **768 nominal
timestamps**: two years × 12 months × four sample days × eight UTC times.
The observation-only schedule intersection contains 6,601 reports, of which
1,589 have known labels (193 positive, 1,396 negative) and 5,012 are unknown.
These are matched observation counts before ERA5 profile-support filtering.
Consequently, 11,400 labeled inventory records must not be reported as the
model's training or validation sample size. Actual fitted sample sizes also
depend on predictor support and are written by each run.

## 2. Frozen observation protocol

### Station selection

The source inventory is the NOAA ISD station-history CSV. The requested years
are **1995 and 2015**. Bounding boxes, elevation thresholds and original-pilot
versus calibration-extension membership are specified in
[`config/mci_calibration_regions.json`](../config/mci_calibration_regions.json).
These are candidate-selection rules, not proof that every selected station is
in cloud forest or representative of a mountain slope.

Within a region, selection ranks stations by requested-year metadata overlap,
then total metadata record span, then station identifier. It selects at most
three station groups. Identifiers within 2 km and 100 m elevation are treated
as conservative co-location candidates, retaining one identifier; this is not
a completed historical station-relocation audit. Selection and the protocol
manifest are saved before reading weather outcomes. Stations are not replaced
because their fog frequency or label availability is disappointing.

The four calibration extensions are Rockies, Andes, Himalaya and Appalachians.
Their results must remain distinguishable from the original eight map-pilot
regions. The extension includes high-elevation airports and open meteorological
sites; these are useful fog-proxy tests but do not independently validate
forest-canopy immersion.

### Reports and time matching

The acquisition uses full NOAA Global Hourly CSV records, including present
weather and quality fields. It does not use ISD-Lite as a replacement for those
fields. Routine report types are `FM-12` and `FM-15`. Each report is matched to
the nearest three-hour UTC target within **30 minutes**. Special and other
nonroutine report types are excluded from the primary panel.

`time` retains the actual report time; `slot` is the nominal meteorological
feature time. One record per `station_id + slot` is retained. Closest time wins;
subsequent ties use report type, valid-field support and a deterministic record
fingerprint, not the positive/negative outcome. Conflicting labels at the same
station and actual time become unknown.

Month, year and day/night context use the nominal `slot`. Solar elevation above
zero defines day. The observation panel also retains `observed_is_day` and
`diel_boundary_mismatch` for the actual reporting time. The calibrator preserves
`time`, accepts the nominal `is_day`, and derives missing daylight from `slot`
when supplied, otherwise from `time`. A boundary test covers a report at
23:55 on December 31 matched to 00:00 on January 1, including a sunrise crossing.

### Three-state target

The implemented target is named
`visibility_and_present_weather_fog_proxy_not_canopy_truth`.
Manual `MW` and automated `AW` weather codes use different definitions and are
parsed separately. Default accepted quality codes are `0`, `1`, `4`, `5`;
`--strict-qc` is an explicitly separate sensitivity run using `1`, `5`.

| Label | Implemented rule |
|---|---|
| Positive, `y = 1` | Accepted current local fog code: manual 42–49 or automated 30/32–35, with accepted visibility below 1,000 m and no conflicting explicit-clear code |
| Negative, `y = 0` | Accepted explicit, non-ambiguous current weather and visibility at least 1,000 m; this supports absence of the specified meteorological fog event, not absence of cloud droplets at the canopy |
| Unknown, missing `y` | Missing/rejected visibility or weather; low visibility without a current local fog code; recent, distant, shallow or patchy fog codes; incompatible fog/visibility reports; conflicting reports |

Rain coincident with an otherwise valid fog-positive remains positive. This
avoids defining the main target only in dry weather. Precipitation is retained
separately: only explicit one-hour amounts are used, and trace amounts are not
silently assigned zero. A calibrated rain-free immersion layer is not produced
by this experiment.

Implementation:
[`kiri/mci_observations.py`](../kiri/mci_observations.py) and
[`scripts/mci_station_inventory.py`](../scripts/mci_station_inventory.py).
Field definitions are linked in the implementation to the
[NOAA ISD format document](https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf).

## 3. Observed support: actual acquisition result

The metadata rules selected **20 stations**. Routine target records were obtained
from **17 stations in seven regions**. Thirty-one station-year files were
downloaded, including five with no eligible routine target records. Four
station-year files were unavailable, and five requested station-years were
outside the selected identifier's metadata period. These cases remain in the
audit; none is filled with invented clear-weather observations.

| Region | Role | Selected stations | Stations with routine records | Routine records | Known labels | Positive labels | Unknown labels |
|---|---|---:|---:|---:|---:|---:|---:|
| Tenerife | Original pilot | 2 | 2 | 7,093 | 938 | 114 | 6,155 |
| Alps | Original pilot | 3 | 2 | 11,372 | 1,812 | 659 | 9,560 |
| Taiwan | Original pilot | 3 | 2 | 3,605 | 1,610 | 475 | 1,995 |
| Rockies | Calibration extension | 3 | 3 | 8,738 | 942 | 40 | 7,796 |
| Andes | Calibration extension | 3 | 3 | 7,618 | 4,378 | 25 | 3,240 |
| Himalaya | Calibration extension | 3 | 3 | 5,896 | 756 | 10 | 5,140 |
| Appalachians | Calibration extension | 3 | 2 | 5,834 | 964 | 86 | 4,870 |
| **Total** | | **20** | **17** | **50,156** | **11,400** | **1,409** | **38,756** |

There are **9,991 negative labels**. The unknown-label share is
38,756 / 50,156 = **77.27%** of received routine target records. Of those unknowns,
31,181 have missing present weather, 4,304 have missing or rejected visibility,
and 2,620 have low visibility without a usable current fog code. The remaining
unknown reasons are retained in `label_reason_counts.csv`.

Maui, Monteverde, Kilimanjaro, Yakushima and Sado had no candidate satisfying
the frozen metadata rules in this source. This is an observation-support gap,
not evidence that these regions lack fog. A lowland station is not substituted
and described as validation of a mountain cloud belt.

`coverage.csv` uses every three-hour UTC target in each requested station-year
as its denominator and reports absent observations, unknown labels, visibility
support, weather support and daylight-specific coverage. Its lower and upper
fog-frequency bounds are worst-case missing-label bounds, not confidence
intervals and not estimates of canopy immersion. Both missing scheduled
reports and unknown received reports must remain visible when interpreting
any conditional frequency.

### Support in the fixed atmospheric sampling schedule

The following counts are obtained by intersecting the acquired observation
`slot` values with `kiri.mci.slots([1995, 2015])`. No model feature or prediction
is required to obtain these counts.

| Region | Matched reports | Known labels | Positive labels |
|---|---:|---:|---:|
| Alps | 1,495 | 225 | 100 |
| Andes | 1,015 | 602 | 3 |
| Appalachians | 768 | 130 | 11 |
| Himalaya | 773 | 119 | 0 |
| Rockies | 1,151 | 155 | 3 |
| Taiwan | 482 | 234 | 58 |
| Tenerife | 917 | 124 | 18 |
| **Total** | **6,601** | **1,589** | **193** |

Himalaya has no observed positive label in this fixed sample, although the
full-year inventory has ten. Its held-out ROC AUC and average precision cannot
be evaluated on this sample. The three positives each in Andes and Rockies
also give little support for a strong regional discrimination claim. Sample
days are not expanded or replaced after seeing these outcomes. These support
limits must accompany any later comparison; a single overall model rank would
conceal them.

## 4. Atmospheric and terrain features

The feature schedule reuses `kiri.mci.slots`: four rotating sample days per
month and 00, 03, 06, 09, 12, 15, 18, 21 UTC. The 1995/2015 schedule has 768
nominal times; a shard requests a time only when the observation panel has a
matching report. This sampling is a feasibility test, not all-hour coverage.

The reader requests ERA5 model levels 88–137 from the configured ARCO archive.
Geopotential is converted to height using 9.80665 m/s². Cloud fraction and the
two wind components are interpolated to each station's own reported altitude
and combined across the four surrounding 0.25° columns. Required-column
failure is retained as unsupported; missing columns are not silently removed
and the remaining weights renormalized. Values above the top level read are
unsupported. Lowest-level substitution below the lowest level is recorded
separately from a position below the actual ERA5 model surface.

Model-surface height comes from the actual surface-geopotential field, with a
cross-year consistency check. It is not reconstructed by subtracting an assumed
near-surface offset from the lowest atmospheric level. Retained fields include
`raw_cf`, `lowest_level_cf`, `height_above_model_m`, `below_lowest_weight`,
`below_model_surface`, `profile_supported`, `u_at_height`, `v_at_height` and
`wind_speed`. Below-model terrain remains a physical-support limitation to
audit; a fitted statistical correction does not demonstrate that valley fog
was dynamically resolved.

GLO-90 provides terrain context. The atmospheric query uses station elevation,
while `dsm_m` and `station_minus_dsm_m` audit disagreement with the surface
model. The terrain calculation uses a fixed **500 m Gaussian smoothing sigma**
before metric eastward and northward gradients. A three-sigma tile-edge buffer
plus one gradient pixel is unsupported. The scale is fixed before validation;
it is not selected on held-out outcomes.

The signed upslope index is

```text
upslope_wind = u_at_height * dzdx_east + v_at_height * dzdy_north
```

Gradients are metres/metre; the index has units m/s and is positive uphill.
`terrain_slope` is in degrees. The logistic terrain candidate also uses the
fixed `terrain_slope * wind_speed` interaction. These are terrain-exposure
predictors, not a resolved 90 m wind simulation or a demonstrated cloud-water
flux.

The executed terrain inventory found no missing source tiles, but Jungfraujoch
lies in the excluded gradient-edge zone, leaving 16 of 17 stations with terrain
support. The reported station altitude exceeds the local DSM by approximately
799 m at Mount Morrison/Yushan, 296 m at Säntis, 241 m at Jungfraujoch and 195 m
at Izaña. These discrepancies can reflect coordinate precision, station siting
and steep subpixel terrain; they are not resolved by fitting a regression.
The underlying values are in
`results/mci_calibration/terrain/terrain.csv` and `terrain_summary.json`.

For Lhasa (`55591099999`), the current station-history position is about 46.3 km
from the coordinates consistently contained in the requested observation
records. The acquisition prefers reported coordinates and elevation, using
history only as a fallback. Stable report coordinates do not settle the station
history; this discrepancy remains an audit item. The full-panel evaluation and
a separate, explicitly labeled station–DSM discrepancy sensitivity must remain
distinguishable.

Each extraction shard writes a ledger, an output table and a manifest. Failed
planned reads make the shard incomplete; combining missing, incompatible or
incomplete shards fails rather than silently shortening the validation panel.
The feature panel records supported profiles and unknown labels. The separate
ERA5 probe reads start/end checkpoints for 1991–2020 at its probe columns;
passing that probe would not establish exhaustive global/time coverage.

Implementation: [`kiri/mci_features.py`](../kiri/mci_features.py),
[`scripts/mci_station_features.py`](../scripts/mci_station_features.py), and
[`scripts/mci_era5.py`](../scripts/mci_era5.py).

## 5. Fixed model comparison and validation

### Prediction target and candidates

The fitted probability is a fog-proxy probability **conditional on a report
having an ascertainable label**. Neither the label definition nor the current
missing-data pattern identifies an unconditional canopy-immersion probability.

| Candidate | Predictors |
|---|---|
| `raw_cf` | Raw ERA5 cloud fraction at station altitude |
| `lowest_level_cf` | Uncalibrated cloud fraction at the lowest ERA5 model level, collocated to the same station |
| `logistic_cf` | Logit of clipped raw CF |
| `logistic_cf_context` | CF logit plus supported seasonal and day/night terms |
| `logistic_height` | CF logit, height above model surface in kilometres, supported context |
| `logistic_height_terrain_support` | Height/context predictors, restricted to exactly the terrain model's training and test eligibility |
| `logistic_terrain` | Height model plus signed upslope index, wind speed, slope and slope × wind speed |

The logit uses a fixed clip of 0.0001 to 0.9999. Logistic regression uses L2
regularization with `C=1`, `lbfgs`, at most 2,000 iterations and no class
reweighting. Features are standardized using training rows only. No gradient
boosting, isotonic fit, MODIS input or model selection from outer scores is
implemented in this pilot.

Each calibrated fold needs at least 40 supported training reports and at least
five labels in each class. Seasonal sine/cosine terms require at least three
training months with at least ten reports in each represented month. The
day/night term requires at least ten training reports in each daylight group.
The context-only ablation is skipped when no context is supported. Missing
terrain is not imputed from other regions.

### Geographic separation and scoring

Every observed region is held out in turn, withholding all of its stations.
Station identifiers and region names are never predictive inputs. Duplicate
station-slot keys and a station assigned to multiple regions are rejected.
Context availability, scaling and fitting use only outer-training data.
Hyperparameters are fixed before the run. Each saved event probability is an
out-of-region prediction; a missing held-out prediction is never replaced by
a fitted-on-all value.

Scores are Brier score, natural-log loss, ROC AUC and average precision
(reported as `pr_auc`). ROC AUC and average precision are undefined for a
single-class test set. Single-class or insufficient training support yields an
explicit skipped fold. Training/test class counts, predictor names and skipped
reasons accompany scores.

For every calibrated model, the raw-CF score uses exactly the same evaluation
rows. Pairwise tables compare calibrated candidates on the intersection of
their out-of-region prediction support. This matters when terrain availability
differs. Matching test rows alone is insufficient to attribute a difference to
wind predictors if training populations also differ: the fixed observation
sample at terrain-unsupported Jungfraujoch contains 98 known reports, including
46 positives.

The direct wind/terrain-increment contrast is therefore
**`logistic_height_terrain_support` versus `logistic_terrain`**. Both candidates
require the same complete terrain inputs for training and testing; the former
fits only CF, height and the same supported context terms. The unrestricted
`logistic_height` remains useful for prediction on broader support, but its
comparison with the terrain model cannot alone identify a wind increment.
Region-balanced summaries first score each region and then average regions
equally. They must not be used to rank models on different supports when the
matched pairwise table is available.

Frequency diagnostics average the predicted probabilities and outcomes in
station × month × day/night groups over the input years. They report bias and
absolute error on matched ascertainable reports. Event scores are not treated
as thousands of independent geographic replicates; this pilot does not report
IID uncertainty intervals.

The four qualifying deployment candidates may be refitted on the full supported
label panel after evaluation. The `logistic_height_terrain_support` comparison
control is evaluation-only and is not serialized as a final model. A final refit requires at least two evaluated regions with
the same predictor schema. No outer-score winner is automatically selected.
Final model objects are serialized separately, and their fitted predictions
never enter validation files. Every summary and model bundle retains
`release_ready: false`.

Implementation: [`kiri/mci_calibration.py`](../kiri/mci_calibration.py) and
[`scripts/mci_calibrate.py`](../scripts/mci_calibrate.py).

### Artifacts and denominators

| Artifact | Meaning |
|---|---|
| `oof_predictions.csv` | Labeled, core-supported rows and exclusively held-out-region probability columns |
| `fold_metrics.csv` | Regional scores, matching raw-CF scores, training/test counts and skip reasons |
| `station_month_diel_frequency.csv` | Conditional frequency bias/MAE on each model's matched report support |
| `region_balanced_metrics.csv` | Equal-region summaries with support counts |
| `pairwise_fold_metrics.csv`, `pairwise_region_balanced_metrics.csv` | Exact paired-support comparisons between candidates |
| `observation_coverage.csv` | Unknown-label and predictor coverage within the input feature panel |
| `summary.json` | Configuration, scope, warnings, final-refit eligibility and metric summaries |
| `final_models.joblib` | Separate development refits, written only when evaluation requirements are met |

The calibration `observation_coverage.csv` counts input feature-panel rows. It
does not replace the acquisition `coverage.csv`, which includes scheduled
times with no observation. An unsupported rerun removes a stale final-model
bundle from a reused output directory.

The optional `lowest_level_cf` comparator is scored only where that input is
finite and between zero and one. An absent input column yields
`missing_columns:lowest_level_cf`; the terrain-height CF is not substituted.
Its output column is `p_lowest_level_cf`. Both uncalibrated baselines remain
separate from the five fitted logistic candidates: seven candidates in total.

### Geometric-support sensitivity

The separate run with `--max-station-dsm-difference 250` retains only records
with a finite `station_minus_dsm_m` satisfying an absolute difference of at most
250 m. It filters before core eligibility and model fitting. A requested filter
without that source column is an error; missing or nonnumeric differences are
not treated as acceptable. `sensitivity_filter` metadata records the threshold,
criterion, original/retained/removed row and station counts, and the absence of
outcome-based selection.

The full input remains the primary run. The geometric sensitivity writes to a
separate directory with `--no-final-fit`, so it cannot overwrite the full-panel
development models or silently redefine the validation population. It checks
sensitivity to a measured station–DSM discrepancy; it does not resolve station
relocation, DSM representativeness or the Lhasa history-coordinate discrepancy.

For later application, calibrate each sampled-time CF and contemporaneous
feature vector, then aggregate its predicted probability. Applying the
nonlinear fitted model to an already averaged monthly CF map is a different
estimator and is not the implemented procedure.

## 6. Reproduction

Run from the repository root. The commands below describe the implemented
workflow; listing them does not assert that their atmospheric and calibration
stages have completed.

```bash
python -m pip install -r requirements-mci.txt
python -m unittest discover -s tests -p 'test_mci*.py' -v

python -m scripts.mci_station_inventory \
  --years 1995 2015 \
  --max-stations-per-region 3 \
  --out results/mci_calibration/observations

python -m scripts.mci_station_features terrain \
  --observations results/mci_calibration/observations/observations.csv \
  --out results/mci_calibration/terrain

python -m scripts.mci_era5 \
  --out results/mci_calibration/coverage

for shard in 0 1 2 3 4 5 6 7
do
  python -m scripts.mci_station_features extract \
    --observations results/mci_calibration/observations/observations.csv \
    --terrain results/mci_calibration/terrain/terrain.csv \
    --years 1995 2015 \
    --shard "$shard" --nshards 8 \
    --out results/mci_calibration/features
done

python -m scripts.mci_station_features combine \
  --root results/mci_calibration/features \
  --nshards 8 \
  --out results/mci_calibration/panel

python -m scripts.mci_calibrate \
  --input results/mci_calibration/panel/panel.csv.gz \
  --out results/mci_calibration/calibration

python -m scripts.mci_calibrate \
  --input results/mci_calibration/panel/panel.csv.gz \
  --max-station-dsm-difference 250 \
  --no-final-fit \
  --out results/mci_calibration/calibration_dsm250
```

`--no-final-fit` on the last command retains held-out evaluation without final
refits. The acquisition also accepts `--history-csv` for a specific metadata
snapshot and `--cache` for source files with recorded hashes. Reproducing this
observation roster requires the same metadata snapshot and region configuration;
future source updates are not silently the same experiment.

[`mci-calibration.yml`](../.github/workflows/mci-calibration.yml) runs tests,
observations, terrain, the coverage probe, eight feature shards, combination,
full-panel calibration and geometric-support sensitivity. The Actions version
runs the eight shards in parallel and
uploads manifests, tables and its package-environment record. Its artifact
directories are shorter than the local example above; the CLIs and sampling
rules are the same.

## 7. Gate before absolute MCI or product release

**The absolute-MCI release gate remains closed.** A useful regional fog-proxy
model would be evidence for the method, but the following evidence is still
needed for the intended all-hour cloud-immersion product:

The public USGS Luquillo catalog description was identified as a potential
source of direct immersion observations. Attempts to retrieve the actual CSV
files returned HTTP 403 at the tested official endpoints. **No independent
Luquillo labels have been acquired or included in this validation.** A catalog
description or published average is not a completed paired-data benchmark.

1. **Observation meaning:** establish correspondence between the fog proxy and
   direct immersion measurements at the relevant surface or canopy, including
   daylight, season and cloud-phase differences. Camera, cloud-water or other
   direct immersion series must be matched to the same places and times.
2. **Ascertainment and missing time:** resolve or explicitly model the large
   unknown-label share and missing scheduled reports, with independent
   validation of the resulting all-time frequency. A low error conditional on
   reported weather cannot by itself establish an unbiased absolute frequency.
3. **Geographic and temporal transfer:** evaluate reliability and frequency
   errors in excluded mountain regions and time periods, with dependence-aware
   uncertainty. The 1995/2015 feasibility design does not validate 1991–2020
   normals or a decadal change signal.
4. **Fine-scale information:** show that terrain terms improve differences
   among nearby sites, beyond CF, height and temporal context, with paired local
   observations. A 90 m output grid and a 500 m terrain smoothing scale are not
   evidence of 90 m effective atmospheric resolution.
5. **Fair product comparisons:** run EarthEnv, CHELSA and additional ERA5
   baselines on compatible periods, outcomes and matched validation stations,
   with equivalent calibration opportunities. **No EarthEnv/CHELSA benchmark
   has been run here, and MODIS is not an input to this pilot.**
6. **Production support:** complete and audit the intended temporal sampling,
   global terrain coverage, height support, extrapolation flags and uncertainty
   outputs before publishing calibrated global rasters. Any later claim about
   rain-free water supply or cloud-base movement requires its own identified
   quantity and validation.

The current development decision is therefore to test the fixed regional
calibration design and report both improvements and failures at their observed
support. Global manufacturing and public absolute-MCI claims depend on the
separate evidence above.

## 10. Source precipitation QC correction discovered by the real run

The first Phase C workflow, run `49260806198`, correctly stopped its coverage
job at seven of the 60 real year-boundary reads. Component-level investigation
found tiny negative surface precipitation at both probe columns on December 31
21:00 UTC in 1993, 1994, 2004, 2006, 2007, 2011 and 2018. The values were
−1.862645149 × 10⁻⁶ mm, or −3.725290298 × 10⁻⁶ mm in 2004. Full height and cloud
profiles were directly rechecked and valid for the first two failing dates.
These observations are recorded in `mci_phase_c/precipitation_qc_diagnosis.json`.

The reader now normalizes only precipitation in **[−10⁻⁵, 0) mm to zero**.
This numerical tolerance is 10,000 times smaller than the 0.1 mm dry-hour
threshold. More negative values and nonfinite values become missing and still
fail the strict coverage gate. Cloud bounds, vertical monotonicity and missing
profile rules are unchanged. Raw minima and clipped/invalid/nonfinite counts
are saved in each probe and feature-extraction ledger.

[ECMWF's ERA5 support reply](https://forum.ecmwf.int/t/negative-values-in-era5-precipitation-data/1636)
explains that very small negative converted ERA5 precipitation may be treated
as zero. Treating these ARCO values as numerical negatives is an inference
consistent with their magnitude and that guidance; this audit does not identify
the exact upstream conversion step. The separate FAQ about de-accumulation of
long forecasts must not be used to assert that specific mechanism for ERA5.
The entire workflow is replayed with this correction; the failed original run
remains part of the execution history.
