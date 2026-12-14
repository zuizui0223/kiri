# V0.39 — matched 2019 source endpoint harmonization

## Outcome and research decision

**Harmonizing the source endpoint gives a small positive error reduction on the fixed mountain cohort, but does not demonstrate a geographically consistent improvement.** With the same 74 training stations, the primary high-elevation RMSE changes from 6.6707 to 6.6133 percentage points. MSE falls by **1.71%**. Both registered regional bootstrap intervals include zero, the equal-zone point estimate is negative, and one zone supplies 97.45% of the positive zone-summed gain. Removing that zone reverses the equal-site result.

The observation comparison is informative: on the common training cohort, only **one of 78,398 jointly known dense-reference slots** changes binary fog status. Most differences involve whether a slot is known at all. The known-slot count falls from 81,213 to 78,482; documented processing does not uniformly increase usable observations. These findings support an archive/report-availability interpretation of this comparison, without identifying a pure decoder effect or establishing physical fog truth.

The fixed-cohort equal-site gain remains positive under the declared unrestricted missing-report bounds. That robustness concerns these same stations and predictions. It does not remove the regional concentration or turn a zero-crossing regional interval into evidence for a general mountain improvement.

The completed comparison is retained as a diagnostic result. It provides no basis for promoting endpoint harmonization as an established general accuracy gain. High-elevation source support remains thin: **seven fitting stations, only three with dense-reference positives**. The separately frozen 48-station high-elevation candidate list remains metadata only.

## Execution and prior results

The protocol, metadata snapshot, scripts, tests and workflow were locked in [commit b4cd78da97baf7be9c373d25bb03d3dfcf45c681](https://github.com/zuizui0223/kiri/commit/b4cd78da97baf7be9c373d25bb03d3dfcf45c681), before any new 2019 GHCNh observation acquisition, fitting or V0.39 target prediction. [Actions run 49293778128](https://github.com/zuizui0223/kiri/actions/runs/49293778128) completed all eight jobs successfully, from **22:09:51 to 22:15:17 JST on 14 December 2026**. Its preflight passed 27 focused tests, reproduced the metadata plan and candidate list, and verified the pinned source and target inputs.

Both the 2025 labels and V0.38 results had already been inspected. This remains a **retrospective development benchmark**. V0.38's negative primary sparse-to-dense result, V0.37's original hourly support failure and the earlier spatial support failure remain unchanged. V0.39 addresses a different contrast on a smaller, explicitly matched training cohort; its error levels cannot be compared with the old 157-station fit to isolate an endpoint effect.

## Source acquisition and the common cohort

All 520 original source stations remain in the ledger. Metadata qualifies 292 for requests; the other 228 are structural exclusions, comprising 217 missing geometry matches, one ambiguous forward match, four reverse-map collisions and six absent 2019 files. All 292 requests were successfully acquired and decoded. Retrieval is **292/292 requested**, or **292/520 of the original frame**; the former is the predeclared acquisition-gate denominator.

| Source quantity | Observed result |
|---|---:|
| Original ledger | 520 stations |
| Metadata-qualified requests / retrieved | 292 / 292 |
| Original V0.38 eligible stations | 157 |
| Original eligible stations inside the request frame | 89 |
| Documented-GHCNh eligible stations | 82 |
| Eligible only under the documented endpoint | 8 |
| **Common fitting cohort C** | **74 stations / 22 zones** |
| Common high / middle / low stations | 7 / 17 / 50 |
| Common high geographic zones | 4 |
| Common elevation range | 1.2–3,479 m |

Fifteen of the 89 mapped original eligible stations do not meet the documented response support requirements. The eight documented-only eligible stations are excluded from both fitting arms. No station is replaced, no agreement threshold is applied, and eligible zero-fog stations are retained.

All four responses use exactly C, with the same six feature sets and equal station weighting. The models retain `StandardScaler`, `Ridge(alpha=10)`, square-root responses, and clipped-to-[0,1]-then-squared predictions. All 22 source-zone-excluded fitting sets pass the prespecified support gates; the smallest contains 67 stations. Exclusion affects the 2019 site calibrator only. The upstream 2024 event models remain unchanged.

| Source response | Positive stations in C | Positive high stations | Positive high reports |
|---|---:|---:|---:|
| Legacy sparse | 31 | 2 | 4 |
| Legacy dense | 47 | 3 | 30 |
| Documented sparse | 30 | 2 | 4 |
| Documented dense | 46 | 3 | 31 |

The sparse response uses the original 48 UTC dates, days 1, 8, 15 and 22 of each month. The dense response uses all other dates. Both retain UTC hours divisible by three and solar elevation at most −5 degrees. Predictor features retain the original six-hour, 192-time calendar. No new weather acquisition, event-model inference, target fitting or target-based tuning occurred.

## What changed in the observations

The table separates the acquisition frame from the actual paired fitting cohort. These are diagnostic scopes, not additional analysis-selection rules.

| Dense-reference diagnostic | All 292 requested stations | Common 74 fitting stations |
|---|---:|---:|
| Nominal three-hour night slots | 333,621 | 85,419 |
| Legacy known slots | 119,255 | 81,213 |
| Documented known slots | 115,529 | 78,482 |
| Jointly known slots | 106,383 | 78,398 |
| Old-only known slots | 12,872 | 2,815 |
| New-only known slots | 9,146 | 84 |
| Binary disagreements among jointly known slots | 1 | 1 |
| Legacy fog-positive slots | 1,606 | 827 |
| Documented fog-positive slots | 1,643 | 833 |
| Old-positive → new-unknown | 21 | 18 |
| Old-unknown → new-positive | 57 | 23 |
| Old-positive → new-negative | 0 | 0 |

Within C, 809 positive reference slots are retained; 18 become unknown, 23 arise from previously unknown slots, and one old negative becomes positive. The latter is a difference between selected archived observations, not evidence that a single decoder was applied to identical raw values: at station `08141099999`, 2019-01-09 06:00 UTC, the old selected FM12 report has 1,200 m visibility and MW10, while the new selected WMO-source FM12 report has 400 m visibility and MW47. Both select the same timestamp, but the archived values differ.

For the seven common high sites, jointly known labels have no binary disagreement, and dense positives change only from 30 to 31. Source endpoint harmonization therefore does not supply a broad new set of high-elevation fog examples. The wider requested-high frame contains 27 sites, of which eight meet documented dense coverage; those counts must not replace the seven-site paired training denominator.

## Unchanged target and primary comparison

All 501 planned target stations and their original 43,680 nighttime weather queries remain supported. All 25 predictor columns are reused. The target reference/weather intersection remains 163 stations: **54 high sites in 12 zones, 38 middle sites in 13 zones and 71 low sites in 28 zones**. Positive-site counts are 28, 30 and 45 respectively. Both prediction modes are available, and all eight fixed groups pass their support gates.

The primary group remains `all_source:high1500`. Its contrast is legacy dense static geometry → documented dense static geometry, with **equal-site MSE reduction** as the primary statistic. Both models use C. Positive gain favors the documented endpoint.

| Primary metric | Legacy dense | Documented dense |
|---|---:|---:|
| RMSE, percentage points | 6.6707 | 6.6133 |
| MAE, percentage points | 2.1414 | 2.1394 |
| Bias, percentage points | −1.3230 | −1.2774 |
| MSE, squared rate fractions | 0.004449771 | 0.004373523 |

The equal-site MSE reduction is **+0.000076248**, with paired-zone 95% interval **[−0.000059922, +0.000281023]**. The equal-zone reduction is **−0.000017691**, with interval **[−0.000209044, +0.000154305]**. These intervals are in squared-rate units, not RMSE units.

Only **26 of 54 stations and four of twelve zones** favor the documented response. Zone `3:4` contributes **97.446% of the positive zone-summed gain**, not 97.446% of the net gain. Omitting that target zone from the fixed predictions changes the equal-site gain to −0.000021493. Zones are the pre-existing 60-degree longitude by 30-degree latitude grid, not countries or independent mountain systems.

### Missing-report sensitivity and its distinct scope

The primary 54 sites retain 62,654 nominal three-hour night slots, 57,554 known labels and 1,175 positive reports. With the stations and predictions fixed, assigning unknown binary labels across the unrestricted declared range yields an equal-site gain bound of **[+0.000040948, +0.000200391]**, entirely positive. The equal-zone bound is [−0.000047770, +0.000267569].

The fixed-cohort equal-site ordering thus survives this missing-label sensitivity. The regional bootstrap instead changes the mixture of evaluated zones. Its interval crosses zero because performance gains are geographically uneven. The bounds are neither population confidence intervals nor estimates of physical fog conditions during unreported hours.

### All fixed endpoint-comparison groups

RMSE is in percentage points; gain and its paired-zone interval are in **percentage-points squared**. The complete machine-readable results retain all model levels and both weighting schemes.

| Site-calibration mode | Target group | Sites | Legacy RMSE | Documented RMSE | MSE reduction | Paired-zone 95% interval |
|---|---|---:|---:|---:|---:|---:|
| All source **(primary)** | High ≥1,500 m | 54 | 6.6707 | 6.6133 | +0.7625 | [−0.5992, +2.8102] |
| All source | All | 163 | 4.1368 | 4.1170 | +0.1631 | [−0.3440, +0.8827] |
| All source | Middle 500–<1,500 m | 38 | 2.6184 | 2.6249 | −0.0341 | [−0.3252, +0.2545] |
| All source | Low <500 m | 71 | 1.3322 | 1.4007 | −0.1872 | [−0.5487, +0.0266] |
| Exclude target zone | High ≥1,500 m | 54 | 6.8116 | 6.7950 | +0.2257 | [−0.4972, +1.1207] |
| Exclude target zone | All | 163 | 4.2226 | 4.2194 | +0.0267 | [−0.2427, +0.3639] |
| Exclude target zone | Middle 500–<1,500 m | 38 | 2.7049 | 2.7181 | −0.0715 | [−0.3938, +0.2267] |
| Exclude target zone | Low <500 m | 71 | 1.3149 | 1.3421 | −0.0722 | [−0.2013, +0.0316] |

![All eight fixed endpoint comparisons under equal-site and equal-zone weighting](figures/ML_V0_39_endpoint_gain.png)

## Named secondary comparisons

In this section, MSE reductions, intervals and missing-report bounds use **squared rate fractions**; RMSE remains in percentage points.

### Documented sparse → documented dense

For all-source high-site calibration, RMSE increases from **6.0345 to 6.6133 percentage points**. Equal-site MSE reduction is −0.000732062, paired-zone interval [−0.002931254, +0.000901678]. Its unrestricted fixed-cohort equal-site missing-report bounds are entirely negative: [−0.001993909, −0.000428484]. This does not demonstrate a benefit from using the denser source response.

Under source-zone exclusion, RMSE decreases from 6.8774 to 6.7950 percentage points and MSE reduction is +0.000112618. Both the paired-zone interval [−0.000360264, +0.000965942] and unrestricted equal-site missing-report bounds [−0.000612627, +0.000290768] include zero. This secondary mode cannot replace the primary endpoint contrast or V0.38's earlier primary result.

### Documented dense static → full dynamic-vertical features

The point reductions are larger: all-source RMSE changes from **6.6133 to 5.4733 percentage points**, a **31.50% MSE reduction**. Source-zone-excluded RMSE changes from **6.7950 to 5.8464 points**, a **25.97% MSE reduction**.

However, their paired-zone gain intervals, [−0.000644111, +0.004669725] and [−0.000624923, +0.004102529], both include zero. A single zone supplies **98.66% and 98.60% of positive zone-summed gain**, respectively; its omission makes either aggregate gain negative. The unrestricted fixed-cohort equal-site missing-report bounds are positive in both modes, but the equal-zone bounds include zero. These are concentrated secondary candidates, not a demonstrated broad dynamic-vertical advantage.

## Scope, verification and next step

The common cohort overlaps 13 of the 501 target station identities and 34 target blocks. Within the 54 high reference targets, two station identities and eight blocks overlap C. Three high targets exceed the source elevation maximum. The upstream 2024 models retain their prior exposure. Source-zone exclusion therefore does not establish independent spatial validation.

The comparison estimates three-hour nighttime fog-report frequencies at coverage-qualified stations. It does not validate hourly fog duration, water deposition, mountain cloud immersion, 90 m terrain products, ecological responses or unsampled mountain areas. Source-fitting uncertainty is omitted from the fixed-model target-zone bootstrap (2,000 draws; seeds 613 and 628).

All 27 focused tests passed in the pinned Python 3.11 runtime. The source artifact audit independently checked the four ZIP digests, all 292 original response-body hashes, compressed raw and decoded-file hashes, and all 520 decoded annual inventories (4,555,200 hourly rows). It replayed their masks, known/positive/month counts and retained ledger identities; all 130 shard-0 paired transitions were also checked against the actual old hourly files.

A separate numerical verifier, importing no project analysis functions and loading no models, reproduced all 192 model-metric sets and all 24 registered group/contrast comparisons, including both seeded regional intervals and the 16 registered weighting/delta missingness bounds per contrast. It also confirmed the identical 74 fit IDs across all responses, all 501 target feature rows, all 1,002 prediction rows, all target denominators and actual common-source overlap. The verification exited successfully. All eight endpoint comparisons have paired-zone intervals crossing zero and negative equal-zone point estimates.

The next experiment should address additional high-elevation source support while retaining explicit coverage and positive-site gates. Its **48 candidates in six zones were selected from metadata before this acquisition**, excluding the identities and blocks of all 520 old source sites and the identities, aliases and blocks of all 501 targets. They have not been acquired or used here. A separately locked acquisition and fitting comparison is needed; candidate counts alone do not establish usable or fog-positive support. The present 2025 benchmark remains retrospective even after adding sources.

## Evidence and reproduction

- [Locked protocol](ML_V0_39_SOURCE_HARMONIZATION_PROTOCOL.md), [machine-readable protocol](evidence/ML_V0_39_protocol.json), [520-station request plan](evidence/ML_V0_39_source_plan.json) and [metadata snapshot](evidence/ML_V0_39_metadata_snapshot.zip).
- [Source acquisition summary](evidence/ML_V0_39_source_acquisition_summary.json), [all paired-slot counts](evidence/ML_V0_39_paired_slot_counts.csv), [source artifact audit](evidence/ML_V0_39_source_artifact_audit.json) and [source acquisition manifest](evidence/ML_V0_39_source_acquisition_manifest.json).
- [Common-cohort source summary](evidence/ML_V0_39_source_summary.json), [all 520 source rows](evidence/ML_V0_39_source_sites.csv.gz), [source model/output hashes](evidence/ML_V0_39_source_manifest.json) and [compact results including common-cohort diagnostics](evidence/ML_V0_39_compact_results.json).
- [Complete evaluation summary](evidence/ML_V0_39_evaluation_full.json), [all 24 group/contrast rows](evidence/ML_V0_39_all_contrasts.csv), [primary zone influence](evidence/ML_V0_39_primary_zone_influence.csv), [all 1,002 fixed station/mode predictions](evidence/ML_V0_39_fixed_predictions.csv.gz), [501 reused target feature rows](evidence/ML_V0_39_target_weather.csv.gz) and [evaluation hashes](evidence/ML_V0_39_evaluation_manifest.json).
- [Independent numerical verification](evidence/ML_V0_39_independent_verification.json), [verifier source](../scripts/verify_v039_fixed_metrics.py), [figure source](../scripts/plot_v039_endpoint_comparison.py) and [execution/artifact receipt](evidence/ML_V0_39_execution.json).
- [Future high-elevation candidates, metadata only](evidence/ML_V0_39_high_candidates.csv).
- [Completed Actions run with original reports, decoded grids and fitted models](https://github.com/zuizui0223/kiri/actions/runs/49293778128).
