# ML-v0.13 — geographic concentration and incomplete-report bounds

V0.12 (49065979858) metadata plan completed: 520 sites, 35 zones,
45019 night slots, no overlap requiring exclusion from the already
geography-separated plan. Acquisition underway. Actual eligible source
sites and labels are not yet known.

Before interpreting V0.11 (49064881154) site-regression improvements,
audit the exact existing 2018 out-of-zone predictions without refit.
Groups fixed: 141 sites with >=80% known label coverage, 183 sites with
>=30 known labels. Verify full weather support, count/observed-rate replay,
same sites and zones. Primary rich versus rich+hybrid, rich+profile
versus rich+profile+hybrid. Raw-profile addition and direct unrefitted
half-mixture controls are secondary.

For equal-site squared rate loss, gain from candidate b over a is
(a-y)^2-(b-y)^2 = a^2-b^2+2(b-a)y. For unknown scheduled report
labels, the hypothetical binary complete-calendar frequency y has
interval [f/n,(f+n-k)/n] where f is known positives, k known binary
reports, n all planned night slots. Thus fixed-prediction loss gain
is affine in y and exact extremal gains follow by choosing one
endpoint per site. Report equal-site and equal-zone aggregate bounds.
These are deterministic bounds on loss conditional on fixed model
outputs and hypothetical missing binary labels; not confidence
intervals, fitted-model bounds or true physical annual frequency.

Sensitivity: constrain the missing-slot positive fraction to within
delta of the observed fraction (delta=0,.005,.01,.025,.05,.1,.25,1),
clipped to [0,1]. Report the smallest delta for which a nonpositive
gain is possible, without claiming that delta is probable or inferred.
Delta=0 assumes matching observed/missing rates; delta=1 unrestricted.
Report only observed pair orders whose intervals are disjoint and
conditional concordance of the same model predictions.

Diagnose equal-site/equal-zone gain, positive-zone count, largest
zone share of summed positive gains, leave-one-zone-out fixed
prediction loss sensitivity, paired zone resampling (2000 draws).
No refitting on deletion, no claiming overlapping crossfit folds are
independent, no site pruning based on results. No new downloads, no
biology, no annual or fine-resolution release. This is separate
from the prospective V0.12 source-transfer computation.
