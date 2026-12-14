# ML-v0.26 — report-level versus site-level calibration objectives

## V0.25 completed

Run 49084964158 succeeded (artifact 16663652817). All 425
source station-years verified, 13653/16266 complete local
weather rows. The matched-source HGBs, fixed 2017 target
23192 rows/246 fog and 46 eligible sites, with half-constant
shrinkage:

| Architecture/input | Event AUC | BSS | Disjoint reference RMSE |
|---|---:|---:|---:|
| Surface/native | .784706 | .016430 | .021716 |
| Surface/local thermo | .920423 | .060995 | .019814 |
| Surface/local all | .912670 | .037595 | .020231 |
| Geometry/native | .822849 | .064550 | .013174 |
| Geometry/local thermo | .912537 | .089657 | .015944 |
| Geometry/local all | .903890 | .078919 | .017362 |

Matched geometry local-thermo improves pooled/within-site
AUC but worsens unshrunk Brier (paired site interval negative)
and disjoint reference MSE even after equal half-shrinkage
(gain -.000080644, zone interval [-.000187678,-.000010352]).
New-block40 site subset agrees. Matched native HGB improves
reference RMSE point estimate relative to original HGB;
do not select it as a validated winner. Surface local-thermo
half-shrunk event Brier gain interval positive, but site
frequency gain interval includes zero. Input-domain mismatch
alone does not explain the event/exposure discrepancy.

## V0.26 fixed objective comparison

Reuse six V0.25 matched HGBs, complete 2024 source records,
original train/cal roles, and archived 2017 predictions.
No learner refit, new weather or target label fitting.
Only original calibration rows with >=5 known complete
reports per station are used for all objectives. Gate
enough(cal,15) and >=30 sites. Freeze one strictly monotone
two-parameter calibration p'=logistic(a+b*logit(p)) of
each original calibrated HGB score, a in [-4,4], b in
[.25,4]. Compare ordinary equal-report log loss,
equal-site log loss (control for unequal report counts),
and equal-site squared residual between mean predicted
probability and observed calibration report rate. Use
the identical fixed bounds and normalized objective
penalty .01*(a^2+(b-1)^2), normalize each objective by
its value at identity. Three deterministic initializations
and choose only minimum source objective. Original score
and fixed half-training-prevalence shrinkage of every
candidate remain controls. No target-based model selection.

Primary comparison site-mean versus equal-site log loss
for the matched geometry/local-thermo learner, and
original versus site-mean as operational diagnostic.
Other learners/objectives are matched controls and
sensitivity; not a multiple-comparison search for winners.
Replay original 23192 target rows, all 54/46 eligible
sites and 47/40 new-block subset. Report invariant pooled
AUC, within-site AUC, Brier, site-mean and centered
Brier components, same-hour site RMSE and disjoint-reference
RMSE/rank, paired site/zone intervals. Calibration source
site rates are sparse observed reports, not long-term truth;
success would suggest an objective-dependent mismatch,
failure would not rule out learning from dense source
exposure observations. All 2017 outcomes already inspected.
No prospective forecast, causal, annual fog or ecology
certification.
