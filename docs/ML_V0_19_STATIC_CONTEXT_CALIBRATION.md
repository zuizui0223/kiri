# ML-v0.19 — can simple static-context calibration replace geometry HGB?

V0.18 completed (49070350783). On identical known night reports
2016/2018/2019, surface-only AUC .854975/.828770/.812829 versus
geometry .945643/.940236/.859694; within-station AUC
.817581/.795339/.797654 versus .863256/.807332/.809126.
Pooled discrimination improvement is substantially larger than
within-site improvement. Brier gains surface->geometry
.00014871/.00179741/.00040304, site intervals respectively
[-.00201992,.00160962], [.00020372,.00376272],
[-.00025825,.00107974]. Static replacement gives essentially
same result. Matched half-shrinkage improves Brier point estimates
all three years, site intervals positive only 2018. 2018
site-mean residual component 70.05% of gain, high1500 85.38%.
2019 centered component positive despite uncertain total; 2016
mean component negative. Do not generalize one decomposition.
Above +100m offset sites show substantial observed fog rate and
surface underprediction, but geometry sometimes overpredicts:
2016 47/466 .10086 observed vs .16651 geometry, 2018 120/964
.12448 vs .14014, 2019 33/663 .04977 vs .06574. Signed offset
strata descriptive only.

V0.19: keep V0.14 surface HGB frozen. Reconstruct identical
2024 augmented-night calibration rows, verify original role
counts. Fit standardized ridge logistic calibrators (C=1) using
only calibration labels and surface raw logits. Fixed feature
sets: margin only; plus absolute elevation; signed height offset;
absolute offset; native lowest-level height; elevation+signed
offset; elevation+offset with margin interactions. The lowest
height is algebraically derived from elevation+2-offset, not
cloud-base height. All models share scaling/penalty recipe;
feature correlations and parametrization limit attribution.
Compare margin vs signed offset, elevation vs elevation+offset,
additive vs interaction and geometry HGB; also fixed half
training-prevalence shrinkage. No fit to any target outcomes.
Replay V0.18 common support and original predictions exactly.
Report Brier, pooled and within-site AUC, site-mean and centered
gain decomposition, site/day/block sensitivity. All target years
previously inspected; diagnostic only. No selection or operational
calibration claim. No new retrieval, ecological exposure or annual
product release.
