# V0.39 — matched source endpoint harmonization

## Scope and timing

V0.38 completed the 2025 three-hour mountain benchmark without demonstrating its primary sparse-to-dense improvement. This new experiment asks whether switching the **2019 site-calibration response** from legacy ISD to the documented GHCNh endpoint changes 2025 prediction, while holding the actual fitting stations and predictor features identical between endpoints.

The protocol and executable implementation are committed before any new 2019 GHCNh observation is acquired, any new model is fitted, or any V0.39 target prediction is generated. Both the 2025 labels and V0.38 performance are already known. This is a retrospective endpoint/archive-policy comparison, not an untouched confirmation, a pure decoder intervention, or a physical-fog validation.

Only source-response harmonization is executed here. A separately fixed 48-station high-elevation addition list is preserved as metadata for a following experiment; no observation or meteorological data for those additions is acquired in V0.39. This ordering separates harmonization from changes in the number and geographic composition of fitting stations.

## Frozen metadata request frame

The audit ledger always contains all **520 original source stations**, at their original V0.27/V0.38 geometries. Mapping uses the frozen GHCNh station list and historical ISD rows overlapping 2019 (`BEGIN <= 20191231`, `END >= 20190101`), the existing 0.001-degree horizontal/10-m elevation tolerances, and the documented year-specific alias rules. Ambiguous matches are excluded without examining observations. Reverse mappings must be one-to-one across all 2019-overlapping historical station identities.

Metadata inspection, before opening new observations, gives:

| Metadata stage | Stations |
|---|---:|
| Original ledger | 520 |
| Unique geometry match | 302 |
| Globally one-to-one match | 298 |
| Matching file present in the 2019 GHCNh inventory | **292** |

The 228 structural exclusions are 217 without a geometry match, one ambiguous forward match, four involved in reverse-map collisions, and six without the required year file. They remain explicitly visible in the ledger. The 292 requested stations include 27 high sites in 13 large geographic zones. Twelve requested stations lack WMO/ICAO aliases; direct verified ISD provenance remains supported, so these stations are retained in the request frame.

The source acquisition gate is **at least 80% of the predeclared 292 requests** successfully acquired and decoded (at least 234). It does not assert 80% GHCNh availability among all 520. This denominator is fixed from metadata before acquisition. No failed request or structural exclusion is replaced, and no geometry tolerance is expanded after seeing reports.

The committed source plan, future addition list, and complete raw metadata snapshot are byte-pinned in the machine-readable protocol. Preflight rebuilds the plan and selected list from the archived metadata, checks their exact hashes, and records the execution commit before acquisition. The metadata inventory contains 17,667 files under the inherited standard 11-character alphanumeric station-ID contract. No extension to otherwise excluded identifier formats is made in this experiment.

## Source responses and unchanged predictors

All source and target outcomes retain UTC hours 00, 03, 06, 09, 12, 15, 18 and 21, solar elevation at most −5 degrees, and the original sampled dates (days 1, 8, 15 and 22 of every month). Sparse responses use those 48 UTC dates; dense responses use all other dates. The source response year is 2019 and the target year is 2025.

Legacy responses are the exact three-hour V0.38 source fields, not the older V0.27 six-hour weather-matched sparse rate or hourly reference. Documented responses are derived using the existing V0.35 GHCNh parsing, source-specific provenance, present-weather definitions and QC, with year-specific 2019 aliases and archive identity validation. Preserve original response bytes, headers, hashes, full hourly decoded lattices, failures and nominal denominators.

On every requested station, also record three-hour paired-slot diagnostics: legacy/documented known slots, positive slots, shared known slots, endpoint-only known slots and label discordance on shared known slots. Read the old decoded hours from the verified V0.38 source shard. These are descriptive diagnostics, never filters or model-selection criteria. The two archives can contain different reports and known-slot sets, so endpoint changes cannot be attributed solely to a decoder-code change.

All original 520 source predictor rows are reused unchanged. They retain their original 192-time six-hour meteorological calendar and fixed upstream scores. All 501 target predictor rows and the target reference are reused byte-for-byte from V0.38. No new weather acquisition or event-model inference occurs in this stage. Upstream models retain their archived 2024 training; harmonizing the site response does not harmonize their training labels retrospectively.

## Identical source fitting cohort

Let C be the intersection of the original V0.38 eligible source set and the newly eligible documented-GHCNh set. New eligibility requires a declared request with successful decoding, dense-reference known fraction at least 70%, at least ten months with half of reference slots known, at least 30 known sparse slots, weather coverage at least 80%, and finite values across all six original feature sets. Preserve every eligible zero-fog station.

Metadata alone bounds C at **89 stations**, including at most **seven high sites in four zones**. Its actual size is determined only by the predeclared source support rules. The old 157-site fit is provenance, not the paired comparator. Both endpoints are refitted on exactly C with equal station weighting.

Require C to contain at least 30 stations in five zones, and at least five positive stations for each of the four source responses: legacy sparse, legacy dense, documented sparse and documented dense. The acquisition gate must also pass. Failure is reported without weakening thresholds or substituting a cohort. No claim of adequate high-elevation training follows from this bridge cohort; a minimum of 30 high fitting sites would be impossible under its known metadata ceiling and is not imposed here.

Fit the four responses across the six unchanged V0.27 feature sets, using `StandardScaler` followed by `Ridge(alpha=10)`, a square-root response and clipped-to-[0,1]-then-squared predictions. Python 3.11 and all six V0.38 package versions remain fixed. No new feature, target threshold, loss weight or target-based tuning is introduced.

Fit all-source and source-zone-excluded variants. Exclusion affects only the 2019 site calibrator. A required unavailable zone-excluded fit blocks the entire secondary mode without removing target zones or blocking a valid all-source primary. A target zone absent from C validly uses the unchanged all-source model for that source-zone-excluded prediction.

## Fixed target analyses

The target remains all 501 original planned stations, all weather-supported in the pinned V0.38 table. Its coverage-qualified subsets remain 163 overall, 54 high (at least 1,500 m), 38 middle (500 to below 1,500 m), and 71 low (below 500 m). Revalidate all metadata, coverage and input hashes. Score the full weather-supported frame before joining target outcomes. Retain all 501 rows and both prediction modes, including unavailable prediction status if a secondary mode is blocked.

**Primary group:** `all_source:high1500`.

**Primary contrast:** `legacy_dense_offset_half_geometry_static` → `documented_dense_offset_half_geometry_static`, fitted on identical C. The metric is equal-site MSE reduction; positive values favor the documented source endpoint.

**Named secondary contrasts:** documented sparse static → documented dense static; documented dense static → documented dense full dynamic-vertical model. Report all model performance levels for the same six fixed feature sets. No comparator, mode, group or metric can replace a blocked or negative primary result.

The eight fixed mode/elevation groups each require 30 sites, five zones and five positive reference sites for inferential summaries. Failed groups retain counts and reasons. Retain RMSE/MAE/bias, equal-site and equal-zone MSE gains, fixed-model target-zone bootstrap intervals (2,000 draws; seeds 613 and 628; 2.5/97.5 percentiles), fixed-prediction single-zone influence, and the existing missing-report sensitivity. Missing-report bounds retain the three-hour nominal denominator and fixed predictions. They are not physical-fog intervals or estimates of source-fitting uncertainty.

Report the actual C elevation range, high-site/positive support and overlap with the target separately from the old 157 fits and all 520 source stations. Keep V0.38's negative primary and V0.37's failed hourly gate unchanged. No performance claim about hourly duration, liquid-water amount, MCI, 90 m terrain products or independent spatial validation follows from this experiment.

## Future high-elevation candidates

The archived metadata pipeline yields 65 potential additional high stations in 48 distinct two-degree blocks, after removing every original source block and every one of the 501 target stations, GHCNh identities and blocks, applying the original regional exclusion and checking the prior pilot exclusions. Deterministic ranking selects one station per block; the stated 24-per-zone cap binds no zone. The frozen list has 48 stations in six zones. Neither fog occurrence nor target residuals enters selection, and there is no replacement based on future observed coverage or positives.

This is a metadata candidate list, not a claim of 48 usable or positive training sites. Its acquisition and any count/composition comparison require a separately locked experiment. V0.39 executes the endpoint comparison first and reports the actual observations and any failed stage without post hoc promotion.
