# V0.37 — prespecified 2025 temporal transfer, mountain primary cohort

## Question and scope

Can the already frozen fog-frequency models transfer to 2025 at stations in previously exposed two-degree geographic blocks? This is a separate temporal study, specified after V0.36 failed its independent spatial support gate and before the new target observations or predictor values were opened. V0.36 remains a failed spatial-support result; the V0.37 panel cannot replace it.

The primary cohort is stations at elevation **at least 1,500 m**, an operational high-elevation cohort rather than a complete definition of mountainous terrain. The outcome is the proportion of known eligible nighttime hourly reports classified as fog. It is not a direct measure of all physical fog, liquid-water content, duration, or a validated mountain raster product.

## Frozen selection

- Plan SHA-256: `a056aaf9780a76b862208876782b8a8aa675ecaf761f003311b48235d631d09e`.
- The frame uses the frozen V0.36 one-to-one, geometry-verified legacy/GHCNh crosswalk and 2025 file inventory, restricted to the 2,048 previously exposed blocks recorded by V0.30, outside the original regional domain.
- Exclude all 14 station IDs, 14 GHCNh IDs, and 13 blocks from the previously examined 2025 pilot. Exclusion covers both frozen pilot and official successor metadata geometry.
- Rank by SHA-256 of `kiri-ml-v037-2025-temporal:` plus the station ID, prioritize elevation bands, retain one station per two-degree block, and cap each 30-degree latitude by 60-degree longitude zone at 24 high, 8 middle, and 6 low stations.
- Selection uses metadata alone. Availability of a verified historical WMO/ICAO alias is recorded but is not a selection criterion; all selected stations remain in acquisition denominators.
- The resulting panel has **501 stations in 34 zones**, including **180 high-elevation stations in 23 zones**, 140 middle-elevation stations, and 181 low-elevation stations. Of the 501, 268 occur in V0.30's prior station-ID exclusion list. This list includes previously planned/used stations and is not a list of model-fitting observations; the remaining stations still share prior blocks.
- The fixed 2025 calendar contains 192 nominal UTC times: days 1, 8, 15, and 22 of each month, at hours 00, 06, 12, and 18. Night is solar elevation at most −5 degrees. This gives **43,680 label-free station-hour queries**. The 48 sampled UTC dates are removed entirely from the dense annual reference.

The machine-readable declaration is [ML_V0_37_protocol.json](evidence/ML_V0_37_protocol.json). Input SHA-256 values are checked by the plan builder; the workflow also checks the resulting plan hash before any observation acquisition.

## Observation definition and support gates

Use the unchanged V0.35 documented MW/AW decoder, source-specific quality rules, routine-report filter, verified station identity and geometry, and hourly matching policy. Source 343 accepts QC 0/1/4/5; sources 220/223 accept QC 1 only. Source 999 and AU are unsupported. Code 99 remains excluded to preserve the legacy endpoint. Unsupported or conflicting information is unknown, not a fog absence. Historical aliases are revalidated against 2025-overlapping station history.

Archive the original complete GHCNh 2025 PSV response bytes, hashes, URL, ETag and Last-Modified metadata; retain a complete hourly decoded record and source/QC/unknown-reason diagnostics. Record every planned station, including download/decoding failures.

The reference support gates, fixed before acquisition, are:

| Requirement | Threshold |
|---|---:|
| Successfully decoded planned station files, all elevations | at least 80% |
| Successfully decoded planned high-elevation station files | at least 80% |
| Known eligible reference hours at an included station | at least 70% |
| Months with at least half of eligible hours known | at least 10 |
| High-elevation reference stations passing coverage | at least 30 |
| Their geographic zones | at least 5 |
| Their stations with at least one positive reference report | at least 5 |

The high-elevation retrieval requirement is an additional conservative gate, declared before outcomes are opened. Failure of a gate stops the inference pipeline; it does not trigger replacement stations, threshold changes, or selection of another primary group. ERA5 acquisition starts only after the reference support gate passes. Model evaluation additionally requires the same frozen weather/feature support checks and 30 stations, five zones and five positive stations for each reported group.

## Frozen model and primary comparison

All event and site models remain unchanged. Use the original model artifacts, the 2019 site-reference training data, and the exact serialization runtime (Python 3.11; NumPy 2.4.6, pandas 3.1.2, SciPy 1.17.1, scikit-learn 1.9.1, XGBoost 3.2.0, joblib 1.6.0). Verify the actual eligible site-model fitting rows from the archived training table; the complete source ID/block list in the bundle describes 520 planned source stations, not the 93 eligible fitting stations.

**Primary group:** `all_source:high1500`.

**Primary contrast:** `sparse_offset_half_geometry_static` → `dense_offset_half_geometry_static`. Positive error reduction favors the model calibrated using the dense source reference. Report RMSE and MAE levels, paired equal-site and equal-zone mean squared error (MSE) reductions and fixed-model zone-bootstrap uncertainty, zone influence and leave-one-target-zone summaries. The fixed equal-site MSE reduction is the primary performance estimate; equal-zone weighting is a prespecified geographic robustness check. Gain and interval values are in squared rate units; they are not differences in RMSE.

**Secondary model contrast:** `dense_offset_half_geometry_static` → `dense_offset_half_full`, testing the frozen extra dynamic vertical information. Other contrasts already provided by the frozen assessment code are secondary and cannot replace the primary result.

**Secondary groups:** all elevations, middle elevations (500 to below 1,500 m), low elevations (below 500 m), and the corresponding `exclude_target_zone` variants. The latter excludes the target zone only from the 2019 site-calibration model. The 2024 event model may still have seen that region; this is not full-pipeline geographic validation.

ERA5 is queried on the fixed label-free 2025 calendar and the original frozen model-level and surface routes. Compute all fixed-model predictions before reading/joining target reference outcomes. No 2025 fitting, threshold tuning, station substitution, feature selection, or outcome-dependent subgroup choice is permitted.

## Missingness and interpretation

At each station, also report the unrestricted binary-outcome interval `[fog / total, (fog + unknown) / total]` over all eligible reference hours. Use the existing missingness sensitivity and interval-based contrast analysis. These are partial-identification bounds for the report-based endpoint; they are not confidence intervals for physical fog. The bootstrap conditions on the fitted frozen models and does not represent joint source-model training uncertainty.

V0.35 demonstrated that stricter, documented successor QC changes the number and composition of known reports, including a large impact at one mountain station. Agreement between matched known reports cannot establish unbiased annual frequency. Any positive V0.37 result is therefore a conditional temporal-transfer result under this observation definition, and must be read alongside coverage, zone influence and missingness bounds.

## Execution status

This document and the protocol hash were prepared before any new panel observations were downloaded. The initial commit freezes the design. Execution results will be recorded separately without rewriting the declared primary comparison or gates.

The acquisition and support diagnosis are now complete: [V0.37 results](ML_V0_37_TEMPORAL_MOUNTAIN_RESULTS.md). The fixed hourly-reference support gate is false, and no predictive evaluation was run.

### Pre-acquisition provenance correction

The first workflow attempt, [49181955749](https://github.com/zuizui0223/kiri/actions/runs/49181955749), stopped at the mandatory plan hash check. All observation and weather jobs were skipped. The locally prepared V0.36 parent and the archived official V0.36 parent had different inventory/parent-plan fingerprints. Independent comparison found that **only those two provenance fields** differed in the V0.37 JSON: every selected site, calendar, exclusion, gate, rank and metadata annotation was identical. The plan CSV, query CSV and all three copied metadata files were byte-identical.

Before any target observations were opened, the plan fingerprint was aligned to the official V0.36 Actions artifact used by the workflow. The initial local fingerprint was `855edd0acf44ff789160db626d4a3eed8060a6f25b69d745cae09d97357c4e90`; the authoritative reproducible fingerprint is now `a056aaf9780a76b862208876782b8a8aa675ecaf761f003311b48235d631d09e`. Strict hash enforcement remains active; no selection or scientific criterion changed. The exact field-level comparison is retained in [ML_V0_37_provenance_correction.json](evidence/ML_V0_37_provenance_correction.json).

The source of the fingerprint difference is S3 pagination: the two metadata-only crawls received different opaque continuation tokens in the 14 raw listing pages. All 13,158 station-year inventory entries (object key, size, ETag and Last-Modified) match. The raw snapshots retain their own true hashes; the workflow now consistently uses the official archived snapshot.
