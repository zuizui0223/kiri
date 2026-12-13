# ML-v0.15 — separate vertical values from model-height geometry and availability

## V0.14 completed

Run 49067451347, artifact 16656640922. Same-row, same-architecture
2024 fit/calibration controls:
- 2018 all 13908/205 fog: surface/elevation/thermo-cover/full HGB
  AUC .82877/.88911/.94503/.94588; BSS .04051/-.60765/.10465/.11124.
- 2018 high1500 2523/112: AUC .78300/.82563/.96080/.96388;
  BSS .07414/-.91810/.16859/.15621. Hybrid AUC .96783/BSS .38338.
- 2019 all 16570/155: surface/elevation/thermo-cover/full AUC
  .81283/.82257/.84770/.84188; BSS -.04085/-.37607/-.02949/-.02271.
- Thermo-cover vs surface+elevation Brier gain intervals positive
  in 2018/2019 all and 2018 high1500; different features include
  model-height offset/stability as well as thermodynamics and cover.
  Additional liquid/ice feature Brier gain uncertain on each supported
  panel. Do not infer a causal contribution of individual features.
- Fixed 2019->2018 site ridge, high-coverage 141 sites: rich climate
  RMSE .044005; rich+surface score .043401; +surface/elev score
  .041717; +thermo-cover .037974; +full .038444; +half constant-
  shrunk thermo-cover .035447; +hybrid .036478. Thermo-cover->full
  site MSE gain -.00003591, interval [-.00010548,.00000438].
  On 183-site sensitivity thermo-cover->full gain -.00005745,
  interval [-.00013404,-.00000058]. Full vs surface/elevation
  score increment uncertain across zones. Even after leaving target
  zones out of source fits, physical mixture vs constant-shrunk
  full has positive gain interval on 141 sites, but largest zone
  supplies 87.55% of summed positive gain. No general superiority.
  Site and event endpoints are distinct; no annual or ecology release.

## Locked analysis

Use same archived 2024 augmented night fit/cal roles and exact original
HGB hyperparameters/Platt calibration; verify role counts. Keep every
same supported 2019 and 2018 scheduled weather row and matched observed
label. Replay site denominators and rates, source eligible213/test183/
high-coverage141. No new retrieval or fit to external event labels.

Nested feature sets: surface+absolute elevation; add model-height offset;
add indicators for availability of near-height and direct-height RH/cover;
then add actual vertical thermodynamic values (stability, lowest T/RH,
near/at-height RH), actual cloud fraction values separately, both together,
then liquid/ice features. Keep the absolute elevation and geometry/mask
controls in all subsequent sets; unlike V0.14, these contrasts are nested.
Availability flags themselves contain information on model support and
can vary with physical fields; not a causal or purely terrain control.
Liquid nearest-level missingness can represent no qualifying modeled
liquid, so final increment includes that information, not only magnitude.
Also compare each score mixed 50:50 with frozen 2024 training prevalence.
No optimized mixture weights, no winner selection.

Report event AUC, within-site AUC, Brier skill and paired site/date/block
Brier gains, high1500 support gate unchanged. Site exposure: same fixed
2019-only ridge on rich climate plus exactly one log-transformed
aggregated score for each model. Primary high-coverage141, sensitivity
183 and exclusion of target zone from source fitting. Evaluate incremental
MSE, rank, separate equal-zone gain, positive-zone count and deterministic
missing-label sensitivity. No new test-year tuning, no spatial independence
claim from repeated panels, no causal partition of effects or verified
fine-resolution/annual/ecological exposure product.
