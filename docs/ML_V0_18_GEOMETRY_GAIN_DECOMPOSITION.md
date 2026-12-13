# ML-v0.18 — distinguish geometric correction from physical fog retrieval

## V0.16 and V0.17 completed

Fresh 2016 (49068375987, artifact 16657596161): 10891 matched known
night reports /98 fog /164 observed sites. Fixed surface+elevation
HGB AUC .912868, BSS -.291282; geometry AUC .945643, BSS .000475.
Paired Brier gain .00260434, site interval [.00070821,.00510608].
Geometry-mask BSS -.003090; thermo-cover -.210401; full -.304730.
Primary fixed half-constant geometry-mask vs half-thermo-cover
Brier gain -.00012203, interval [-.00030482,.00003113], not
supported. 2016 high1500 916/40 fog/17 sites: half-mask/thermo-cover/
full BSS .215629/.187291/.153159. Extra liquid fields worsen the
high-elevation half-shrunk score (site interval entirely negative).
2016 high-coverage112 site transfer rich climate RMSE .018368,
rich+half-mask .018726, rich+half-thermo-cover .018858. On 137
sites with >=30 labels, RMSE improves .038292 -> .033373 -> .032130
but the primary geographic interval includes zero. No general
site-frequency increment or new ecological release.

V0.17 (49068891124, artifact 16657057796): between-site height-offset
variance fractions .999999104 (2018), .999998629 (2019). Median
within-site SD .2138/.2053 m, median ranges .9185/.8680 m.
2018 actual/static BSS .164211/.163989; 99.9712% of observed
surface+elevation-to-geometry Brier gain reproduced by static
replacement. 2019 actual/static BSS .002609/.002685. Static,
monthly and rotated offset values essentially indistinguishable;
2018 high1500 exact same event scores. Dynamic contribution not
established. Height offset is essentially a static mismatch between
station elevation and the lowest native model-level height, NOT
a measured cloud-base height or moving fog contact boundary.

## V0.18 fixed diagnostic

The earlier geometry gain is relative to an absolute-elevation
model with poor calibration. Use the *stronger* frozen surface-only
HGB from V0.14 as a control on the exact same 2016/2018/2019
weather and observed labels; verify frozen geometry replay and
same denominators. Also compare the static offset replacement.
No refit, no new weather, no selection of a winner. Fixed half-
constant shrinkage for every learner. Report pooled, between-site,
within-site pair-weighted and equal-site AUC. Decompose row-weighted
Brier improvement exactly into squared site-mean residual and
centered error components; report equal-site gains, paired site
bootstrap, day/block sensitivities for total gain, separate fog and
nonfog contributions. Fixed signed height-offset strata below -100m,
within +/-100m, above +100m are descriptive. Primary question is
whether geometry improves over surface-only, and whether improvement
is mainly mean calibration or time-varying discrimination.

All three years inspected before V0.18; not another pristine test.
Within-site error can change through interactions of static context
with surface weather. Neither decomposition nor feature replacement
proves cloud-contact causation. No annual, 90m, plant-height or
ecological exposure certification. Preserve separate physical-height
and inverse-SDM work. 
