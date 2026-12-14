# ML-v0.25 — matched-domain local weather training and calibration

## V0.24 completed

Run 49084472438 succeeded, artifact 16663149714. All 54 NOAA
station-year files retrieved, 27024 archived report rows, 24315
with complete local weather before common label/model masks.
Common evaluation 23192 known rows/246 fog/54 sites.
ERA5-local RMSE T 2.49394 K, depression 2.62342 K, wind 1.99371 m/s.
Native -> observed thermodynamics substitution AUC:
surface .781143 -> .888992; geometry .818476 -> .892003;
within-site .784320 -> .877446 and .833364 -> .896904.
BSS .021868 -> .049318, .061917 -> .065252. Site bootstrap
Brier gain intervals include zero. Local wind alone lowers
point BSS and AUC; full substitution gives intermediate AUC.
46 eligible sites: geometry native vs local thermo vs local-all
reference RMSE .018536/.021556/.023149; observed matched sample
.007739. Site intervals include zero. Thus concurrent local
weather carries discrimination information, but substitution
does not establish improved frequency predictions. Same-time
weather can respond to fog, be assimilated into reanalysis,
and differ from original training domain.

## Fixed matched learning diagnostic

Substitution used a learner trained on coarse reanalysis with
local values from a different domain. Test whether the lack
of spatial improvement is explained by this mismatch rather
than lack of predictive information in the measured weather.

Reconstruct exactly original augmented 2024 night train/cal
role counts and source station-year keys. Retrieve original
NOAA routine reports for those pinned rows only. Reuse the
V0.24 decoder, exact actual timestamp, station coordinates,
elevation and fog-label replay. Conflicting report weather
duplicates become missing. Four station shards; retain failed
retrievals in denominator, no source selection by fog class.
Require >=80% complete weather in BOTH original roles, plus
unchanged 30-positive train /15-positive cal support gates
from enough(). If blocked, preserve diagnostics, no relaxation.

For both surface and geometry HGB architectures, use identical
complete source rows, original hyperparameters and train/cal
roles. Inputs: native ERA5, measured T/depression with ERA5
wind, all measured T/depression/wind. Compare:
1. frozen original HGB with frozen calibration;
2. same frozen HGB and source-only new Platt calibration;
3. same architecture refitted on the corresponding domain,
   source-only train fit/cal fit. Matched native retraining
   controls for complete-case source selection. Use fixed
   original training prevalence for 50:50 shrinkage; also
   retain raw scores. No tuning or selecting variants on 2017.

Replay V0.24 exact 23192 common 2017 rows and original frozen
scores, 54 sites and 46 eligible reference sites, 47/40 new-block
subset, source ID/block disjointness. All variants same target
rows and target static offset. Primary matched-native versus
matched-local-thermo Brier and reference MSE gain, additional
local wind sensitivity. Frozen-local versus recalibrated-local
tests calibration contribution; recalibrated versus matched
tests conditional learning contribution. Report pooled/within-site
AUC, Brier skill, same-hour and disjoint-reference site RMSE/rank,
paired site/day/block or zone bootstrap. No target fitting.
2017 already inspected and current weather may be influenced by
fog; this is diagnostic, not independent future prediction,
causal separation, annual physical fog or ecological exposure
certification.
