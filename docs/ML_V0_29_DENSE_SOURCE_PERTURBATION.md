# ML-v0.29 — source-region perturbation of dense-reference learning

## V0.28 completed
Replacement run 49087821102 succeeded, artifact 16664754552.
All V0.27 saved predictions exactly replayed. Static geometry,
exclude-target-zone: 2016 34 sites/13 zones RMSE .042143→.032496,
2018 64 sites/20 zones .036975→.027304, reused 2017 54 sites/18
zones .021949→.022309. The two original-year gains survive
equal-zone weighting and deleting any single target zone
from the fixed-prediction score. Positive target-zone gains
9/13 and 14/20; largest positive-zone share .8391 and .8486.
2017 gain uncertain, negative point estimate after source
target-zone exclusion. Full-score results have same limitation.
Do not claim universal improvement. Equal-zone unrestricted
missing-report lower bound is negative in 2016, positive in
2018 for both primary score families. High-elevation support
limited: source 6/93 >=1500m, target 4/34, 9/54, 9/64
(2016/17/18). Reference coverage selection and previously
inspected 2017 outcomes limit inference.

## V0.29 fixed source perturbation
V0.28 deleted target zones without changing trained models.
Test a distinct issue: whether the apparent learning benefit
depends on a few *source* regions among the fixed 93 sites.
Reuse V0.27 source table and V0.28 fixed target cohorts.
Only two pre-specified feature sets: static geometry and
full vertical score beyond rich climate + static offset.
Pair sparse and dense label fits on identical source rows;
unchanged standardization, sqrt-rate ridge alpha10, clipped
inverse transformation. First replay both saved predictions
exactly. Delete each of the 23 source zones and repeat both
all-source and exclude-target-zone fits, preserving original
class/geography support gates. Separately draw 300 source
zone-cluster bootstrap samples with replacement, fixed seed
629, paired across both predictors, both training targets,
and three target years. Bootstrap is all-source only.
Record all blocked perturbations, do not relax gates or
silently replace samples. No target labels used in fit or
model selection.

Report gain range, median, positive replicate count,
equal-zone gain and fixed-prediction missing-report lower
bound for each perturbation. Source-only resampling quantiles
are conditional on these previously inspected target cohorts;
not independent validation or joint population confidence
intervals. Do not use this diagnostic to select the best
source regions, tune model parameters, or promote a global
ecological raster. Preserve 2017 negative/uncertain result.
No new weather or labels.
