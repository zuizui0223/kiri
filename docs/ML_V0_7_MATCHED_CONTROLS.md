# ML-v0.7 — equal-complexity controls and cross-year replication of probability mixtures

## Rationale
2018 independent night-calendar validation (49047884070) showed a favorable
secondary fixed 50:50 physical/HGB mixture: all 13908/205 fog, Brier skill
.11124 -> .24905; >=1500m 2523/112, .15621 -> .38338. The prespecified
context-dependent offset gate did not outperform the common mixture.
V0.6 (49057226246) examines equal-weight constant and site-mean controls
on 2018; it is running at this protocol checkpoint.

It is insufficient to compare a tuned physical mixture to an untuned
constant-shrinkage control. This diagnostic gives competing combinations
the same one-dimensional calibration optimization and tests recurrence
across the archived station panels without acquiring any new data.

## Locked comparison
Use the exact 2024 original fit/cal split and V0.4 three-date-fold OOF
calibrator reconstruction. Reproduce calibration counts and each frozen
common physical mixture weight within 1e-10; fail on mismatch. Hold all
trained base learners fixed. For HGB, XGB and offset-XGB independently,
compare pure learner; fixed 50:50 physical and training-prevalence mixes;
physical and constant-prior mixes at the same frozen common weight;
independently optimize the ML weight for a constant training-prevalence
mixture and for a constant 2024 OOF physical-mean mixture. Also fit a
physics-free *explicit prior* control, an ordinary HGB/XGB ensemble with
one convex weight (both learners still use meteorological/profile
predictors). All optimization uses Brier loss on 2024 OOF calibration
rows only, with weights constrained to [0,1]. Freeze control weights
before opening external prediction tables. No test labels in fitting.

Primary retrospective comparison is augmented night HGB physical mixture
versus optimized constant-prior, optimized constant-physical-mean and
HGB/XGB ensemble. Fixed 50:50 contrast and other learners/scopes are
sensitivities. Assess separately on 2018, 2019 main, 2019 elevation
stratified, regional 2020 and outside-region 2023 (no pooling of years
or overlapping panels). Report >=1500m subgroup only as confirmatory
support-gated diagnostic. All candidates have identical rows.

## Estimands
Report pooled AUC/AP, Brier skill, within-station AUC, station mean
squared-error/centered-error decomposition, equal-station Brier gains,
site mean rank on >=30 known records and paired site-rank sensitivity.
Use aggregated cluster sums for row-weighted paired Brier bootstrap
(800 draws, separate station/date/block resampling; no assumption of
joint independence). For 2018 additionally retain full scheduled
weather-supported means, observed missingness bounds and station-order
identification; do not repeat global ranks as high-elevation ranks.
No new fitting on external observations, no selection of a winner as
independently confirmed. Prior years already inspected, and 2019
panels can overlap. Improvement from combining different functions of
the same ERA5 fields is complementary information/model structure,
not independent physical observations or a causal mechanism.
No annual fog hours, fine-grid or ecological exposure product.
