# ML-v0.20 — do modeled fog scores add spatial information beyond static geometry?

## Completed V0.19

Run 49070583715 succeeded (artifact 16658045710). Fixed 2024
surface HGB raw-margin calibrator versus margin+signed model-height
offset versus geometry HGB, same external rows:

| Year | Margin AUC | Signed-offset AUC | Geometry AUC | Margin BSS | Signed-offset BSS | Geometry BSS |
|---|---:|---:|---:|---:|---:|---:|
| 2016 | .854975 | .904714 | .945643 | -.014651 | -.048807 | .000475 |
| 2018 | .828770 | .925573 | .940236 | .041030 | .149889 | .164211 |
| 2019 | .812829 | .833278 | .859694 | -.038983 | .002032 | .002609 |

Signed-offset Brier gain over margin-only .00158171 in 2018
(site interval [.00051687,.00297040]), .00038037 in 2019
([.00021904,.00055060]), -.00030489 in 2016
([-.00214565,.00088134]). Half-constant shrinkage makes point
gains positive all three years but 2016 site interval includes
zero. 2018 signed-offset within-station AUC .795679 versus
margin .795339; 98.94% of raw Brier gain is site-mean residual
component. Absolute elevation and model lowest height alone
worsen calibration in 2018/2019. Additional margin interactions
do not consistently improve Brier. Static additive context
recovers much pooled discrimination, not temporal discrimination.
All targets previously inspected; no new prospective validation.

## Fixed analysis

V0.11–0.16 compared fog-score summaries to rich surface climate,
but did not include the raw static relative-height feature in
the site regression comparator. This is an important alternative
explanation for a putative extra ecological exposure axis.

Reuse exact archived 2019/2018/2016 nominal-night calendars,
weather and frozen V0.14/V0.15/V0.19 event scores. Replay V0.18
common rows and old score means, and V0.19 known-row signed-offset
scores. Aggregate every common supported scheduled slot, not
just observed labels. Static offset is mean station+2m minus
lowest modeled geopotential height, in km; also compute its
absolute value and the corresponding modeled lowest-center
height. No new weather or event fit.

Use identical 2019-only ridge alpha=10/sqrt-rate regression and
site eligibility as V0.12: 213 source sites/31 zones. Primary
target is 2016 (112 high-coverage sites); 2018 (141) comparison,
>=30 known-label sensitivities (137/183), and leave-target-zone-out.
All target years already inspected; these are fixed retrospective
tests, not a new independent holdout.

Baseline rich climate; matched one-feature additions of signed
offset, absolute offset, lowest-center height or linear elevation.
Stronger baseline rich climate+signed offset; each subsequent
model adds exactly one log1p(mean probability/.01) feature:
surface HGB, static geometry HGB, signed-offset calibrated
surface HGB, geometry+mask, thermo-cover, full. Also fixed
half-training-prevalence mixtures. Primary contrast stronger
baseline+half-surface vs stronger baseline+half-static-geometry;
also stronger baseline alone vs +half-static-geometry, and
+half-static-geometry vs +half-full. Other contrasts descriptive.
Report site RMSE, rank, zone-bootstrap MSE gain, equal-zone gain,
positive-zone count, concentration, missing-report deterministic
bounds and identifiable pair order. No target label fitting,
no tuning, no repeated model choice on target outcomes.

Do not promote a new ecological covariate if the gain is not
stable over the two high-coverage transfer panels. A supported
increment would still be a statistical predictive contribution
conditional on this comparator, not causal fog exposure, annual
physical frequency, fine-grid accuracy or a release gate. Retain
negative results. Further modeling requires a genuinely distinct
validation target rather than tuning on these same years.

## Execution repair

Initial run 49074230319 failed before producing results: the 2016
site archive uses unprefixed score names whereas the 2018/2019
archive uses mean-prefixed score names. Concatenation introduced
columns that collided in the V0.18 score replay (KeyError surface_elev).
Commit a6e2ed22230b76211128e4b598893744ce595e28 restricts the replay
input to the original mean-prefixed schema. All score/denominator
replay checks and the locked statistical protocol are unchanged.
Replacement run 49074545509. No scientific result from the failed run.
