# ML-v0.17 — what does the relative height feature actually represent?

V0.16 (49068375987) fixed-model 2016 plan completed: 288 stations,
26 zones, 25250 scheduled night slots, 34 high1500 sites. Excluded
2996 IDs and 1760 blocks. All 288 station downloads completed,
10891 geometry-matched binary labels/98 fog before weather matching.
Weather acquisition in progress. No 2016 model-result selection.

V0.15 geometry improved event Brier skill considerably; its height
offset is station elevation+2m minus the modeled lowest-level
geopotential height. This can encode mostly static unresolved terrain,
not necessarily dynamic cloud contact. Diagnose using the exact
previously inspected 2018 and 2019 full scheduled weather and
frozen V0.15 geometry/surface-elevation models. No 2016 data read.
No fit or new weather. Reproduce original V0.15 masks, station
counts and actual geometry-model score means before comparisons.

Decompose height-offset variance into row-weighted between-station
and within-station terms; also within-station/month variance,
median station SD/range. Because geometry is fixed at each site,
within-station height offset variations reflect modeled lowest-level
height variations, not a moving station. Use the same frozen HGB
geometry model with observed model offset, station-wide mean offset,
station-month mean offset, and fixed one-position chronological
rotation of offset within each station/month. Full supported
scheduled weather only, before labels. The rotation preserves
the within-month offset distribution but changes alignment with
the surface predictors. Static mean may use future weather; this
is retrospective feature intervention, not forecast evaluation.
No interpretation as physical interventions; off-manifold inputs
and shared correlated surface fields limit attribution.

Primary event contrast static vs actual, alongside original
surface+elevation baseline and month/rotation controls. Brier,
AUC, within-station AUC and paired site/day/block intervals
on exact common known rows, high1500 original support gates.
Report direct aggregated model means versus observed matched
rates, not newly fitted site regressions. Compare equal-site
RMSE, rank, zone-bootstrap MSE gain and fixed-prediction
missing-label sensitivity for complete-weather sites. No new
independent confirmation or target tuning. If static replacement
retains most improvement, do not equate height-offset utility
with temporal three-dimensional fog physics. Even positive
dynamic gain is model-specific, not causal cloud-contact proof.
