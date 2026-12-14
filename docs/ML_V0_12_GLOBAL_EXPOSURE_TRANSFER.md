# ML-v0.12 — global-source spatial exposure transfer

V0.11 completed (49064881154, artifact 16655487177). Primary 2020→2018
site transfer blocked as specified: 158 source sites but only two
30x60-degree zones, below minimum five. 2018 leave-zone-out sensitivity
183 sites/25 zones: rich surface climate RMSE .05693/rho .25586;
+raw profile .05744/.31944; +hybrid .03933/.36407;
+profile+hybrid .03450/.40008. Both hybrid increments had positive
point gains but zone-bootstrap intervals included zero. On high
label coverage 141 sites, rich .04548, +hybrid .04223, +both .04419.
Direct unrefitted 50:50 score means RMSE .02398 and .02067 respectively;
not evidence of incremental skill over an equally validated climate
model. No ecology release.

Replace insufficient geographic source with existing 2019 global
calendar metadata (520 planned sites, 49042745373), not new stations
chosen on fog. Exclude all 2018 target IDs/2-degree blocks and 2024
fit-source IDs/blocks including the full original regional plan.
Use the same fixed 192-slot calendar and nominal night, all remaining
station-times independent of actual report availability. Acquire
18-level ERA5 and surface weather for these queries, no new fitting of
event models. Reuse frozen 2024 augmented night HGB/physics scores
with exact runtime versions. Join archived NOAA labels only after
prediction, exact metadata coordinates within .001 degrees/10m,
nominal night and report night. No substitution of sites after seeing
labels. Use fixed V0.11 feature summaries and regression (alpha10,
sqrt-rate, train-only standardization); source is exclusively 2019.
2018 target site predictors reused exactly, no target training.
Primary >=80% known-label coverage, sensitivity >=30 matched labels,
weather coverage >=80%, unchanged site/zone/positive gates.
Secondary leave-target-zone-out source fit. Report RMSE, bias, rank and
paired zone-bootstrap MSE gain. This addresses cross-year/block
transfer of spatial frequency beyond surface climate, not a pristine
holdout for earlier event accuracy or biological causality. No annual
or high-resolution fog layer. Keep V0.62–64 parallel work unchanged.
