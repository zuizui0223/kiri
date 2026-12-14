# ML-v0.14 — matched nonlinear climate controls for vertical exposure

## Completed V0.12 and V0.13

V0.12 (49065979858; artifact 16655444649) completed. 520 planned
2019 sites, 45019 night slots; source 213 eligible sites, 51 positive,
31 zones. Primary 2018 coverage>=80% 141 sites: rich RMSE .044005,
+profile .043654, +hybrid .036478, +both .034217; corresponding
rho .36678/.42452/.44626/.46088. Rich vs hybrid zone-MSE gain
.00060583 [-.00004247,.00181779]. >=30-label 183-site sensitivity
rich .056395, +hybrid .046737, +both .045220; rich vs hybrid
gain .00099608 [.00001040,.00230685]. Excluding the target zone
from 2019 fit: high coverage rich .045213, +profile .044755,
+hybrid .043980, +both .043520. Only the small raw-profile gain
interval is positive in that high-coverage geographic sensitivity
(.00004123 [.00000404,.00008819]); hybrid gain interval includes
zero. Direct unrefitted half mixture RMSE .020669/.023976 on
141/183 sites, but zone-influence diagnostics below caution
against extrapolation. No uniform incremental skill claim.

V0.13 (49066537022; artifact 16655428945) completed on fixed V0.11
2018 OOF predictions, NOT on V0.12 transfer predictions. 183 sites:
rich->rich+hybrid MSE gain .00169408; worst-case unknown scheduled
binary-label bound [.00052334,.00322524], positive conditional
on frozen predictions. 17/25 zones positive; largest zone supplies
62.03% of summed positive gain; all single-zone deletion gains
positive with fixed predictions; zone resampling interval includes
zero. 141 high coverage sites: gain .00028529; lower bound .00006498;
14/25 zones positive, largest positive share 82.68%, one zone deletion
reverses gain. Identified order pairs 2848/16653 (17.10%) in 183
sites; rich .76211 vs +hybrid .82128 concordance. No inference about
unidentified pair orders, full annual climatology or re-estimated models.
 
## Locked V0.14 analysis

A learned fog score can outperform summarized surface weather simply
because an event learner preserves nonlinear combinations before time
aggregation. To isolate incremental *profile-feature* utility, reuse
identical original 2024 augmented-night train/cal rows and V0.48 HGB
architecture and Platt calibration. Fit surface-only, surface+station
elevation and thermo+cloud cover controls. Use archived full HGB
and physical proximity calibration without refitting. No new event
data. Compare full vs thermo_cover for liquid-feature increment and
surface+elevation vs full for profile-feature increment, with caveat
that full includes height-offset/stability features instead of
absolute elevation. Match shrinkage via 50% of frozen training
prevalence for each HGB; hybrid remains 50% full HGB + 50% physics.
A constant mixture does not change direct ranks; log transformation
before site ridge can change the covariate scale. No tuning of weights.

Replay archived 2019 and 2018 full weather and frozen HGB/physics
predictions, verify original scores, station/slot/coordinates, masks,
site counts, weather coverage and original means. Aggregate only
common weather-supported scheduled slots, independent of observed
label availability. Event metrics on common known labels, same
reference prevalence, separate site/date/block sensitivities.
Site model primary: identical V0.11 fixed ridge on sqrt observed
rate, 2019 source 213 sites, 2018 high-coverage 141 sites;
each rich+score model adds exactly one log1p(mean/.01) feature.
Compare rich+surface+elevation score vs rich+full score and
rich+thermo_cover score vs rich+full score, also constant-shrunk
HGB vs physical mixture. No fitting on 2018. 183-site and
exclude-target-zone sensitivity. Report direct unrefitted means,
RMSE/rank, paired geographic MSE gain, positive-zone share and
fixed-prediction missing-label bounds. All panels previously
inspected, no pristine confirmation; a profile increment is
predictive information in this feature set, not direct evidence
of causal cloud physics or an ecology-ready annual map.
