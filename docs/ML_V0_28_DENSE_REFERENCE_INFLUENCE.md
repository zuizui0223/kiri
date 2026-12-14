# ML-v0.28 — audit dense-reference learning transfer and regional concentration

## V0.27 completed
Run 49086785560 succeeded. All 520 source sites replayed.
93 dense source sites / 23 zones / 67 positive sites.
2016 target 34 sites, 2018 target 64 sites. Models frozen
before additional target reference retrieval. Same 93 source
sites, predictors, ridge and calibration recipe for sparse
versus dense training.

| Target | Mode | Static geometry sparse | Static geometry dense | Full sparse | Full dense |
|---|---|---:|---:|---:|---:|
|2016|all source|.036884|.032471|.032115|.027258|
|2018|all source|.031103|.027610|.032436|.027706|
|2016|exclude target zone|.042143|.032496|.043952|.035732|
|2018|exclude target zone|.036975|.027304|.040661|.032986|

All eight paired zone-bootstrap MSE gain intervals positive.
Leave-target-zone-out unrestricted missing-report lower
bounds positive for both predictors in both years:
static .00005151/.00019510; full .00013417/.00026841
(2016/2018). Some all-source bounds cross zero.
Dense static->dense full incremental improvement supported
in 2016 all-source but not 2018; under zone exclusion
both years have negative point gains with intervals crossing
zero. Do not promote full vertical model over static geometry.
Coverage selection is substantial: 93/520 source, 34/288
2016, 64/357 2018.

## Frozen follow-up
Use V0.27 saved models and prediction tables; replay every
2016/2018 prediction on the original common eligible sites.
Compare sparse versus dense target learning, equal-site and
equal-zone MSE gains and paired zone bootstrap, counts of
improved sites/zones, largest share of positive zone gains,
fixed-prediction leave-one-zone-deletion minima, unrestricted
missing-report gain bounds and partially identified rank orders.
Keep separate the original all-source models and the previously
frozen models excluding each target zone. Zone deletion is
not model retraining. Document coverage and elevation support.

Apply the same pre-existing V0.27 models to the archived
V0.21 2017 fixed reference and feature table (54 eligible sites,
18 zones; 47 new-test-block subset). Verify source station
and geographic block disjointness, exact original target gate,
and fixed common predictors. No refitting, acquisition, candidate
selection or threshold relaxation. 2017 outcomes already inspected
in V0.21–26; this is a retrospective transfer check of fixed
V0.27 models, not a new untouched holdout. Primary contrasts
are sparse versus dense source learning with static and full
scores. Also assess incremental static/full information beyond
matched rich climate, not claim all geographic effects are
mechanistic. All targets remain routine report rates, not
physical annual fog truth. No operational raster or ecological
layer release.

## Execution repair

Initial run 49087673342 failed before any regional influence results:
accessing the archived mode column as z.mode resolved the pandas
DataFrame.mode method. Commit 5671c4c242b4f5b394a062fcc81464c0c8844e3c
uses explicit z["mode"] column indexing. Replacement run 49087821102.
No changes to frozen models, cohorts, target outcomes, contrasts, or
statistical methods. No scientific result from the failed run.
