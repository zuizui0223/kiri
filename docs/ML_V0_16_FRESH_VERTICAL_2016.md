# ML-v0.16 — prospective fixed-model validation on new 2016 station blocks

V0.15 completed (49068002288, artifact 16656517900). 2018 all 13908/205:
surface+elevation BSS -.60765, +height offset .16421, +support masks
.16586, +thermo .15725, +cover .17699, +both .13355, +liquid/ice
.09826. Height-offset increment robust in both 2018 and 2019 site
cluster sensitivities. After equal 50% constant shrinkage, 2018
geometry/mask .15718 -> thermo+cover .23077 -> full .24036;
2018 high1500 .23274 -> .35483 -> .37183. The first increment
has positive site-cluster intervals, not in 2019. 2018 high1500
liquid increment after shrinkage positive but raw negative.
2019 geometry BSS .00261, geometry-mask -.00158, thermo-cover
-.02311, full -.01730; no general incremental effect established.
Height-offset feature is a modeled support/terrain relation, not
measured cloud contact. V0.15 fixed 2019-to-2018 site regressions
(high coverage141): rich RMSE .044005, geometry-mask .040910,
thermo .038943, thermo-cover .039201, full .038237;
zone-excluded .045213/.044724/.044651/.044810/.044547.
Small liquid incremental gain in nested regressions is not
consistent with V0.14 nonnested result; no model selection here.

V0.16 freezes every V0.15 event learner and the exact 2019-source
site ridge models before any 2016 reports or weather are acquired.
Source eligibility must replay 213 sites/31 zones/51 positives.
Fixed primary event contrast half_geometry_mask vs half_thermo_cover
on all common 2016 night labels; same contrast for high1500
and fixed-site high-coverage frequency predictions. Secondary
half_thermo_cover vs half_full, raw geometry vs surface_elev,
all >=30-label sites. No target-year fit or calibration adjustment.
Keep all candidates, no choice of winner based on 2016.

Select new metadata-only 2016 stations, outside original region,
exclude every ID/block from V0.5 prior exclusions plus 2018 ML,
2017 onset, 2018 mountain and 2019 main metadata. One site per
2-degree block, high elevation prioritized, max8 per zone/band.
Fixed192 slots, nominal night. Require >=100 sites/12 zones,
retain geometry-mismatched reports unknown and no replacement.
Query same 18-level ERA5 and surface features regardless of reports;
join actual labels after all event and site predictions computed.
Common support, label counts, gates, event Brier/AUC/within-site,
paired site/date/block gain, site equal-site RMSE and zone bootstrap,
fixed-prediction missing-label sensitivity. No claims of independent
physical causation, annual frequency, true cloud occupancy or fine-grid
accuracy. Fresh year and blocks relative to the explicitly listed
panels, not a claim that all Kiri studies have never inspected 2016.
