# ML-v0.8 — can high station AUC transfer to within-cell discrimination?

V0.5 independent 2018 regional-external night station panel achieved high
pooled AUC and useful Brier skill for simple physical/ML mixtures. This
does not establish local atmospheric discrimination. The frozen V0.6
and V0.7 shrinkage controls (49057226246, 49057979932) are still running
at this specification checkpoint.

## Fixed local challenge

Reuse the exact completed V0.30 strict independent-year challenge archive
(48978403073, artifact 16618802217), selected in V0.29 before weather and
satellite matching. Both endpoints have routine observations in the same
native ERA5 column and nominal time but opposite fog labels. Original
principal set: 105 daytime and 103 nighttime pairs, <=10 min observed
report lag, >=0.5 km separation, different actual GOES pixels. Verify
original pair support against archived metrics before any new filter.
Retain all historical baseline predictions, including satellite-only
and fused optical/thermal estimates. Do not refit any base learner.
Compare V0.48 frozen physical proximity, logistic/RF/HGB/XGB,
XGB-offset and fixed 50:50 physical mixtures; archived V0.4 common
weights are secondary. Verify original library versions. Nominal
illumination must agree with the archived actual regime and all
competing models must share the same supported rows. Report any loss
of pairs. Regional models must retain the original training
station/2-degree block separation. For augmented models exclude every
station with a row in any source 2024 training block or overlapping
training ID; report changed support, and do not compare different
scopes as if tested on identical pairs.

Primary retrospective contrast: regional HGB versus 50:50
physical/HGB on the original distinct-pixel night challenge,
with plain XGB vs XGB-offset, original ERA5 and satellite comparisons,
daytime, <=50 m elevation-matched pairs, >=4 km/<=100 m pairs and
stronger negative visibility as sensitivities. No tuning or winner
selection. Count ties as half; equal weight per native cell/time
after averaging all pairs therein. Original gates >=30 mixed
cell-times, >=10 dates and >=10 positive stations. Separate day
and spatial block paired bootstrap intervals. If support is insufficient,
only report descriptive counts and rankings.

## Limits

These pairs are selected conditional on opposite outcomes. They support
conditional discrimination only, not overall ROC-AUC, Brier, calibrated
probabilities, prevalence or annual hours. The strict 2021 challenge was
previously inspected in V0.30; this is a new-model retrospective test,
not an untouched project holdout. ERA5 geometry/height features may vary
within a column; a satellite pixel label is not an independent local
atmospheric truth. No 90 m map certification, true cloud occupancy or
ecological release. No new weather acquisition.
