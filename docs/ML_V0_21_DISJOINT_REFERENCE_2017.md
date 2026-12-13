# ML-v0.21 — sparse modeled exposure versus disjoint dense observation days

## V0.20 completed

Schema-only repair run 49074545509 succeeded (artifact 16659816101).
High-coverage2018 (141 sites) rich/offset/offset+half-surface/
offset+half-static-geometry/offset+half-signed-calibration/
offset+half-full RMSE .044005/.041440/.040162/.040379/.036415/.035851.
Static-geometry->full MSE gain .00034521, zone interval
[-.000000062,.00102827]; 97.56% of summed positive regional
gain from one zone. Leave-target-zone-out .044874->.044801
with interval including zero. Primary stronger control half-surface
vs half-static-geometry: -.00001748, interval includes zero.
High-coverage2016 (112 sites) corresponding RMSE
.018368/.018342/.018549/.018699/.018648/.018725.
No increment beyond raw static height reproduces across both
high-coverage targets. >=30-label sensitivities show some small
liquid-feature increments but no uniform spatial benefit or
general improvement over simple calibrated surface scores.
Do not select a complex score from these reused panels.

## New target, no further model tuning on these years

Existing site regressions target observed rates on the SAME
sparse calendar used to construct predictor summaries. Even a
successful test need not demonstrate persistent exposure.
V0.21 instead tests sparse modeled summaries against a temporally
disjoint dense report-rate reference. Use V0.65's archived annual
2017 routine station reports (49066003702; 412 metadata sites,
1,184,365 known labels, 11,085 positives), not new downloads of
observations. Year previously inspected for calendar sampling and
temporal models, NOT a pristine project-wide holdout. New target
for these particular fixed event/site scores.

Freeze 2019 source-only site ridge alpha10/sqrt-rate coefficients
from exact V0.20 source feature table (213 sites/31 zones).
Also freeze source regressions excluding each target geographic
zone. Fixed candidates: rich surface climate, +static signed
height offset, +half-surface, +half-signed-calibration,
+half-static-geometry, +half-full. No 2017 fitting or model
selection. Reuse 2024 event learners/calibrators unchanged.

Plan all V0.65 metadata sites disjoint from 2019 source plan
and 2024 fit plan/observed blocks and IDs, irrespective of
target labels. Flag overlap with 2018/2016 prior test blocks
and IDs as a separate sensitivity. Fixed original 192 slots
(48 days x four UTC hours), nominal night. Reference consists
of ALL remaining nominal-night hours excluding every one of the
48 sampled UTC days (not merely sampled hours). Strict geometry
matching <=.001deg/10m and nominal night in both subsets.
Reference coverage >=70%, >=10 months with >=50% of planned
reference night labels. No minimum observed sample coverage
in primary group; separate >=30 labels and >=80% sensitivities.
Before expensive ERA5 acquisition, check reference support:
>=30 sites/5 zones/5 positive sites. If blocked, preserve result,
do not relax or replace stations. All retained metadata sites
queried if gate passes, not only fog-positive or dense sites.
Score on same common scheduled ERA5 surface/18-level profile
support as V0.20; require >=80% weather coverage. No report
labels in weather request or target prediction fit.

Compare frozen score/site-regression predictions of finite
disjoint reference rate, paired zone MSE gains and rank, plus
deterministic missing-report bounds. Observed sparse sample
frequency is an empirical sampling benchmark on same eligible
sites when >=30 labels; not an upper bound. Primary comparison
rich+offset+half-surface vs +half-static-geometry and vs
simple signed correction (separate), static vs full. No target
threshold or model selection. Reference is a finite routine
night-report frequency, not physical annual fog, continuous
duration, local raster truth or biological validation. No
ecology-ready product certification.
