# V0.38 — retrospective transfer with matched three-hour reference outcomes

## Design status and question

This protocol is locked before reacquiring the 2019 source observations, fitting the new site calibrators, or generating 2025 predictions. It is declared **after** the V0.37 target labels and hourly/three-hour/six-hour coverage summaries were inspected. It is a retrospective benchmark, not a fresh holdout or an independent spatial validation. V0.37's original hourly support gate remains false (29 high sites, minimum 30).

The question is whether denser source reference observations improve prediction of a three-hour nighttime report frequency in the already fixed 2025 target frame, when sparse and dense source responses have the same time grid and decoder. The primary cohort is stations at least 1,500 m above sea level; it is an operational elevation band, not a comprehensive mountain classification.

## Fixed source and target frames

Source: all 520 planned 2019 stations in the archived V0.27 plan. Preserve the original station geometry, 48 sampled dates, fixed meteorological predictor features and source exclusions. The V0.27 520-row source archive and its 93 eligible fits are verified as provenance; **93 is not the new training size**.

Target: all 501 stations in the immutable V0.37 plan, including all 180 high sites, the same pilot exclusions, previous spatial exposure and 43,680 label-free queries. No station is added, replaced or chosen by model performance. The observed three-hour reference support is already known to be 163 stations, including 54 high sites in 12 zones with 28 positive sites. This is reference support only; the final weather-supported intersection is still unknown.

The source/target artifact identities and input hashes are recorded in [ML_V0_38_protocol.json](evidence/ML_V0_38_protocol.json). Source observations are reacquired because V0.27 retained annual summaries rather than complete decoded hours. Archive complete original response bytes, URL/ETag/Last-Modified and SHA-256, and the full nominal hourly lattice. Require exact replay of all 45,019 archived sparse source labels and each station's original hourly reference counts before using the new source responses. A failed download or replay remains in the 520-site denominator and is ineligible; no replacement is selected.

## Matched three-hour outcomes

The outcome grid is UTC hours **00, 03, 06, 09, 12, 15, 18 and 21**, with solar elevation at most −5 degrees. Use the same three-hour/night grid in source and target years.

- Sparse source response: known-report fog fraction on all three-hour nighttime slots **on** the original 48 sampled UTC dates.
- Dense source response: known-report fog fraction on the same three-hour grid **outside all** 48 sampled dates.
- Target reference response: the dense three-hour definition in 2025, from the archived V0.37 hourly decoded files. Replay the original hourly and six-hour-sample counts before deriving new three-hour counts. Retain all 501 stations and all original failed-hourly-gate information.

Thus the primary sparse/dense comparison varies reference temporal coverage while holding cadence, phase, source decoding and the paired source cohort fixed. The archived six-hour sparse rate is only a provenance check; it is not the sparse training response for V0.38.

The **predictor sampling calendar** remains the original 192 nominal six-hour times in both years, restricted to night. Source predictors are reused unchanged; target ERA5 predictors use the same route and definitions. This predictor calendar is separate from the three-hour reference-outcome grid.

The 2019 legacy ISD endpoint and its quality rules are retained to reproduce the original source archive. The 2025 endpoint retains the V0.35 documented GHCNh MW/AW/source-specific-QC rules. Matching cadence does not remove that observation-policy shift. Comparisons are conditional on these known-report endpoints and coverage selection, not physical fog truth.

## Source-only fitting and gates

Consider all 520 source stations. A source station enters the paired fit only if it has successful exact archive replay, dense three-hour coverage at least 70%, at least 10 months with half of eligible reference slots known, original predictor weather coverage at least 80%, finite values across every fixed feature set, and at least 30 known sparse three-hour labels. Both sparse and dense calibrators use exactly these same rows with equal station weighting.

Require at least 80% of the 520 source stations successfully retrieved/replayed, at least 30 paired fitting stations in five zones, and at least five positive stations for each sparse and dense response. No source threshold or model is adjusted after seeing the new fit cohort.

Preserve the six V0.27 feature sets, StandardScaler followed by Ridge with **alpha=10**, a square-root response, and prediction clipped to [0,1] then squared. Only the 2019 site calibrators are fitted. All parent event, surface, geometry and context models remain frozen. Use Python 3.11 and the original exact six-package serialization runtime.

Fit all-source models and source-zone-excluded variants. The latter exclude a target zone only from the 2019 site calibrator, not the upstream 2024 event models. If a required source-zone-excluded fit fails its source gate, report that secondary mode as blocked without dropping zones, substituting all-source fits for that missing fit, or suppressing a valid all-source result. For a target zone absent from the source fit, the all-source model is the valid unchanged source-zone-excluded model.

## Target support, comparisons and interpretation

The new target reference contract requires at least 80% overall and high-band retrieval, 30 high sites, five high zones and five high positive sites under the three-hour coverage definition. This is a V0.38 condition, not a changed V0.37 gate. Weather acquisition requires both source-fit and target-reference gates. Recheck support after requiring at least 80% common weather coverage and all finite fixed features.

**Primary group:** `all_source:high1500`.

**Primary contrast:** sparse three-hour `offset_half_geometry_static` → dense three-hour `offset_half_geometry_static`. Primary statistic: equal-site mean squared error reduction. Positive values favor dense-source calibration. Report RMSE/MAE levels, equal-zone MSE reduction, fixed-model paired-zone and equal-zone bootstrap intervals, influence and missingness bounds alongside it. Gain intervals have squared-rate units, not RMSE units.

**Secondary contrast:** dense static geometry → dense full dynamic-vertical model. The existing additional contrasts are secondary. Fixed groups are all sites, high (at least 1,500 m), middle (500 to below 1,500 m), and low (below 500 m), for both source modes. A group needs 30 sites, five zones and five positive reference sites for inferential metrics. Failed groups retain support counts only. No group or comparator can replace the primary result.

Score the complete weather-supported target frame before joining target outcomes. No 2025 fitting, tuning, feature selection, threshold optimization, station substitution or performance-based filtering occurs. Retain raw predictions, weather predictors, full planned/fit/target denominators and source overlap flags.

Use the existing fixed-prediction missing-label sensitivity and unrestricted interval `[fog / total, (fog + unknown) / total]`, now with the **three-hour** denominator. Preserve 2,000 zone-bootstrap draws, seed 613 for the paired equal-site interval and seed 628 for the equal-zone interval, with the 2.5th and 97.5th percentiles. Bootstrap intervals condition on the frozen fitted source models and do not include their training uncertainty. They are descriptive here because the cadence protocol followed target-label inspection. Any benefit is conditional prediction of the specified observed report frequency; it does not validate hourly duration, liquid-water amount, MCI, a 90 m product, or ecological response.

The execution preflight records the Git commit, this protocol's byte hash and every pinned input hash before source acquisition. Report the new source fit's elevation distribution and actual fitted-source station/block overlap with the target, separately from overlap with all 520 planned source stations. The 2019→2025 description concerns the site calibration; upstream event models were trained on 2024 data.

Results will be recorded separately after execution, including negative results and any blocked stage.
