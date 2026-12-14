# V0.38 — matched three-hour source calibration and 2025 mountain transfer

## Outcome

**The complete run succeeded, but the prespecified primary comparison did not demonstrate an improvement from the denser source reference.** All 54 eligible high-elevation targets remain after weather filtering. Their static-geometry RMSE is 6.8785 percentage points with the sparse source response and 7.0209 percentage points with the dense response. Dense calibration has 4.18% higher MSE on this observed cohort; both registered target-zone bootstrap intervals include zero. This negative point estimate does not establish deterioration in a broader population.

All eight fixed mode/elevation groups passed their support gates. The source-zone-excluded comparison has a positive, qualified secondary result, while the dynamic-vertical increment is not stable across modes. Support sufficient to compute these comparisons is distinct from evidence of improved performance.

The protocol, scripts, tests and workflow were committed together in [5c671f033480446c08cda3e6929767d9d8f0fe01](https://github.com/zuizui0223/kiri/commit/5c671f033480446c08cda3e6929767d9d8f0fe01), before any new source acquisition, fitting or target prediction. [Actions run 49258079147](https://github.com/zuizui0223/kiri/actions/runs/49258079147) passed all 23 focused tests and the six source-input hashes, canonical target-plan hash and target metadata contract. The execution preflight recorded protocol SHA-256 `d330db7fd5477937cfd4d3a709c05f36c8a78711802410ae101417c2327c27cc`.

This is a **retrospective benchmark**. The 2025 labels and cadence diagnostics had already been inspected before the three-hour comparison was selected. Locking the analysis before new predictions does not make it an untouched holdout. V0.37's original hourly support failure and V0.36's spatial-support failure remain unchanged.

## What the comparison measures

The outcome is the frequency of fog-positive reports among known reports on the UTC 00/03/06/09/12/15/18/21 grid, restricted to solar elevation at most −5 degrees. Both 2019 training responses use the same legacy ISD decoder and three-hour phase:

- Sparse response: the 48 original sampled UTC dates, comprising days 1, 8, 15 and 22 of each month.
- Dense response: all other UTC dates in the same year.

Both calibrators use exactly the same fitting stations. Their meteorological predictors retain the original six-hour, 192-time nominal calendar. The sparse/dense comparison therefore fixes cadence, decoder, feature definitions and the fitting cohort, while changing the source reference's temporal coverage. It also changes the calendar windows and their missing-report patterns; it is not a randomized sample-size experiment.

The 2025 reference uses the same three-hour nighttime grid outside the 48 dates, retaining the documented GHCNh decoding policy. The source/target observation-policy difference remains. The 2019→2025 description refers to the site calibrator; upstream event models retain their archived 2024 training.

## Source acquisition and paired fitting

All 520 originally planned source stations were reacquired. Every station reproduced its old hourly reference, and all 45,019 archived sparse labels—including unknown labels—matched exactly. New raw response bytes, URL/header/hash provenance and each complete 8,760-hour decoded lattice were archived in the four source artifacts. Original V0.27 response bytes were unavailable; this establishes label/summary replay, not byte identity with those original downloads.

| Source quantity | Result |
|---|---:|
| Planned / downloaded / replayed stations | 520 / 520 / 520 |
| Original sparse labels replayed | 45,019 / 45,019 |
| New paired fitting stations | 157 |
| Large geographic zones | 29 |
| Sparse-positive fitting stations | 55 |
| Dense-positive fitting stations | 96 |
| High stations, at least 1,500 m | 10 |
| Middle stations, 500 to below 1,500 m | 45 |
| Low stations, below 500 m | 102 |
| Fitting elevation range | 1.2–3,479 m |

The 157 stations all passed dense-reference coverage, monthly coverage, new sparse-known-count, weather and finite-feature gates. The twelve all-source site models use these identical 157 rows: six fixed feature sets for each response, with `StandardScaler`, `Ridge(alpha=10)`, square-root responses and clipped-then-squared predictions. No event model was refitted.

The new cohort retains 92 of the old 93 fitting stations and adds 65. One old station is excluded because its new three-hour reference coverage is 67.64%, below the unchanged 70% requirement; its old hourly coverage was 74.04%. The original 93 is provenance, not the new training denominator.

All 29 source-zone-excluded fits pass their source gates. Their smallest remaining fitting set contains 143 stations; the minimum positive-site counts are 46 for the sparse response and 84 for the dense response. Exclusion applies to the site calibrator only, with the upstream event models held fixed.

The high-elevation training support is limited: only two of ten high source stations are sparse-positive and three are dense-positive, with four and 30 positive reports respectively. The global source gate passes, but this is weak direct coverage of high-elevation fog. This limitation is retained when interpreting the mountain comparison.

## Target reference support

All 501 planned stations remain, including all 180 high stations. Every original hourly reference and six-hour sampled count replays, and all 501 archived decoded-file hashes match. The new reference support is:

| Target group | Planned | Reference eligible | Zones among eligible | Positive eligible stations |
|---|---:|---:|---:|---:|
| All | 501 | 163 | 28 | 103 |
| High, at least 1,500 m | 180 | 54 | 12 | 28 |
| Middle, 500 to below 1,500 m | 140 | 38 | 13 | 30 |
| Low, below 500 m | 181 | 71 | 28 | 45 |

The high reference cohort has 62,654 nominal three-hour night slots, 57,554 known labels and 1,175 positive reports. All 192 planned meteorological times and all 43,680 station-time queries were retrieved and retained on the common feature path. All 501 stations are weather-supported, so the final reference/weather intersection preserves every eligible station in the table. Geographic zones are the existing 60-degree longitude by 30-degree latitude grid, not countries; exclusion blocks are 2 degrees by 2 degrees.

Among the 54 high reference stations, two share an exact source-fitting station ID and eight lie in a source-fitting block. Three exceed the new fitting elevation maximum of 3,479 m; the target maximum is 3,968 m. Previously exposed geography and the upstream event models preclude an independent spatial-validation claim.

## Fixed performance comparison

The primary group is `all_source:high1500`, and the primary contrast is `sparse_offset_half_geometry_static__dense_offset_half_geometry_static`. Its primary statistic is equal-site MSE reduction, with positive values favoring the dense source response. The predefined secondary contrast is dense static geometry versus the dense full dynamic-vertical model.

### Primary high-elevation comparison

| Metric | Sparse source response | Dense source response |
|---|---:|---:|
| RMSE, percentage points | 6.8785 | 7.0209 |
| MAE, percentage points | 2.0676 | 2.0856 |
| Bias, percentage points | −1.6095 | −1.6761 |
| MSE, squared rate fractions | 0.004731399 | 0.004929238 |

The equal-site MSE reduction is **−0.000197840**, with the paired-zone 95% interval **[−0.000662545, +0.000060517]**. The equal-zone reduction is −0.000037733, with interval [−0.000333283, +0.000173937]. These intervals have squared-rate units, not RMSE units.

Dense calibration lowers squared error at 28 of 54 sites and in six of twelve zones. Removing each target zone from the fixed predictions leaves the aggregate gain nonpositive in eleven of twelve omissions. The primary result is therefore not a geographically consistent gain from the dense source response.

### Missing-report sensitivity

For these same 54 stations and fixed predictions, the unrestricted binary missing-report assignment gives an equal-site MSE-gain interval **[−0.000423518, −0.000087326]**. Both endpoints are negative: changing the labels of unknown nominal three-hour slots within the declared bounds cannot reverse this cohort's equal-site loss ordering. The equal-zone bound is [−0.000366725, +0.000042168], so that stronger statement applies specifically to equal-site loss.

This calculation varies unknown labels while retaining the same stations and fitted predictions. The zone bootstrap varies the regional composition of the assessment. They address different uncertainty questions; the missing-report bound is not a population confidence interval and does not establish physical fog truth.

### Secondary geographic exclusion

When each target zone is excluded from the 2019 site calibration, the same sparse-to-dense static comparison has a positive MSE reduction of **+0.000110224**, paired-zone interval **[+0.000010336, +0.000277339]**, and equal-zone interval [+0.000029998, +0.000374455]. High-site RMSE declines from 7.1960 to 7.1190 percentage points, a 2.13% reduction in MSE. Eight of twelve zones favor the dense response, and every single-zone omission retains a positive aggregate difference.

This is a prespecified **secondary, mode-dependent** result. Its unrestricted equal-site missing-report interval is [−0.000025249, +0.000239420], which includes zero. It cannot replace the negative all-source primary, and it does not constitute independent spatial validation: source-zone exclusion affects the site calibrator, while the 2024 event models retain their prior regional exposure. The different signs motivate a future test of regional transfer; they do not demonstrate its mechanism.

### Dynamic vertical increment

The named secondary comparison, dense static geometry → dense full dynamic model, changes high-site RMSE from 7.0209 to 6.9043 percentage points under all-source calibration. Its MSE reduction is +0.000162282, with paired-zone interval [−0.000023442, +0.000514390]; the equal-zone interval also includes zero. One zone accounts for 95.1% of the positive zone-summed gain.

Under source-zone exclusion, the dynamic increment reverses: RMSE increases from 7.1190 to 7.3086 percentage points and MSE reduction is −0.000273671, with paired-zone interval [−0.000864210, +0.000014847]. A stable incremental benefit from dynamic vertical features is **not demonstrated** here.

### All fixed groups

The table and figure retain every predefined group. RMSE is expressed in percentage points; MSE reduction and its paired-zone interval are scaled to percentage-points squared. A positive reduction favors the dense static source reference.

| Site-calibration mode | Target group | Sites | Sparse RMSE | Dense RMSE | MSE reduction | Paired-zone 95% interval |
|---|---|---:|---:|---:|---:|---:|
| All source **(primary)** | High ≥1,500 m | 54 | 6.8785 | 7.0209 | -1.9784 | [-6.6254, +0.6052] |
| All source | All | 163 | 4.2230 | 4.2940 | -0.6044 | [-2.0490, +0.2101] |
| All source | Middle 500–<1,500 m | 38 | 2.6278 | 2.6324 | -0.0239 | [-0.2782, +0.2442] |
| All source | Low <500 m | 71 | 1.1232 | 1.0637 | +0.1300 | [-0.0870, +0.4471] |
| Exclude target zone | High ≥1,500 m | 54 | 7.1960 | 7.1190 | +1.1022 | [+0.1034, +2.7734] |
| Exclude target zone | All | 163 | 4.4059 | 4.3514 | +0.4775 | [+0.0399, +1.1241] |
| Exclude target zone | Middle 500–<1,500 m | 38 | 2.6798 | 2.6419 | +0.2018 | [-0.2470, +0.6128] |
| Exclude target zone | Low <500 m | 71 | 1.1574 | 1.0907 | +0.1499 | [-0.1229, +0.5198] |

![All eight fixed sparse-to-dense source comparisons](figures/ML_V0_38_mse_gain.png)

No alternative group, feature set or mode was promoted to replace the primary analysis.

## Interpretation limits

The comparison concerns the specified observed report frequency at supported stations. It does not by itself validate physical fog truth, hourly duration, liquid-water amount, mountain cloud immersion, a 90 m map, ecological responses, or unsampled mountains. The source/target decoding shift, reference-coverage selection, sparse high-elevation source positives and previously inspected target labels remain part of its scope.

Target-zone bootstrap intervals use 2,000 draws and the frozen seeds 613/628, condition on the fitted models and omit source-fitting uncertainty. Missing-label sensitivity uses the three-hour nominal denominator, with the unrestricted rate interval `[fog / total, (fog + unknown) / total]`. These intervals cannot establish the physical state of unreported hours.

## Verification and research decision

The 23 source/reference/transfer tests passed in the pinned Python 3.11 runtime. A separate verifier, importing no project analysis functions and loading no models, reproduced the primary RMSE, MAE, MSE and both seeded intervals directly from the archived tables. It also checked all eight group gates, all 501 planned weather rows, final target denominators and actual fitted-source overlap. Additional independent arithmetic verified the stated missing-report bounds and named secondary contrasts.

The new dense source calibrators are retained as evaluated candidates; this result provides no basis for promoting them as an improvement to the primary mountain prediction. The next scientific priority is broader, harmonized high-elevation reference support: ten high source stations, only three with dense-reference positives, are a thin basis for general mountain calibration. The present result does not identify that scarcity as the cause of the error pattern. Future calibration changes should have a separate protocol and an independently assessed target; this already inspected 2025 cohort remains a retrospective benchmark.

## Evidence

- [Locked protocol](ML_V0_38_THREE_HOUR_PROTOCOL.md) and [machine-readable protocol](evidence/ML_V0_38_protocol.json).
- [Source fitting summary](evidence/ML_V0_38_source_summary.json) and [all 520 source station rows](evidence/ML_V0_38_source_sites.csv).
- [Target reference summary](evidence/ML_V0_38_reference_summary.json), preserving the original failed hourly gate.
- [All comparison results](evidence/ML_V0_38_evaluation_summary.json) and [complete execution summary, compressed](evidence/ML_V0_38_evaluation_full.json.gz).
- [All 1,002 fixed station/mode prediction rows](evidence/ML_V0_38_fixed_predictions.csv) and [all 501 target weather-support rows](evidence/ML_V0_38_target_weather_support.csv).
- [Independent verification result](evidence/ML_V0_38_independent_verification.json), [verifier source](../scripts/verify_v038_fixed_metrics.py), and [evaluation hashes](evidence/ML_V0_38_evaluation_manifest.json).
- [Execution and artifact receipt](evidence/ML_V0_38_execution.json).
- [Actions run with raw-source, decoded-reference, fitted-model and meteorological artifacts](https://github.com/zuizui0223/kiri/actions/runs/49258079147).
