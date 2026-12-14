# ML-v0.11 — vertical information beyond conventional climate summaries

V0.10 weather retrieval completed 206/206 station-time rows, 97/97 times,
36 stations (49059370982). Initial evaluation failed due to a missing XGBoost
dependency, not data acquisition. Evaluation-only replay 49064569415 completed
(artifact 16654399208). On 53 strict same-column lag1 pairs, observed
temperature contrast RMS 2.08241 K, bilinear .57341 K (27.5%), fixed lapse
.19466 K, nearest 0. Temperature RMSE nearest 2.08241, bilinear 1.81622,
lapse 2.12809 K; bilinear rank rho .51922, lapse -.17399. Bilinear dewpoint
depression rho .00690; on 50 two-lag pairs cooling rho .10946, cooling RMS
.27578 vs observed 1.22540 K. Bilinear lower-T fog concordance .52830 vs
nearest .5, interval includes zero. Static surface geopotential unavailable:
optional orography correction not evaluated. Local modeled contrast is
attenuated; no universal lapse correction or new local fog skill.

Parallel physical V0.60 (49059339549) found no 2019 site-frequency gain
beyond rich surface climate for the surface-only temporal model. The
present branch uses actual lower-atmosphere cloud/liquid fields and a frozen
physical/ML mixture, so tests a distinct incremental information question.

Reuse exact 2020 label-independent scheduled night weather (49043420360),
anchor predictions (49045271635), and 2018 full scheduled weather and frozen
predictions (49047884070). Verify station-slot identities, original known
label counts and geometry, no source/target station or 2-degree block overlap.
For all site predictors, use identical complete weather/score slots regardless
of observed-label availability. Keep all planned sites and report coverage.
Require >=80% common weather coverage and >=30 matched known labels.
Primary train equal-site ridge alpha=10 on sqrt matched observed frequency
in 2020 only, fixed standardization, clipped squared back-transform; test
2018 >=80% matched label coverage. Sensitivity all eligible >=30 labels,
and within-2018 leave-entire-30x60-degree-zone-out diagnostic. Minimum 30
sites, 5 positive sites, 5 zones both source and target, no relaxed thresholds.
Report rate RMSE, bias, Spearman, paired zone-cluster gain, direct unrefitted
physical/HGB/50:50 mean scores.

Fixed models: source mean; basic (geo, T/depression/wind mean/sd); rich
(add quantiles and near-saturation/calm fractions); rich+six raw profile
summaries (low-level RH, cloud, liquid mean/exceedance, liquid proximity,
direct height support); rich+one log-transformed frozen 50:50 HGB/physical
exposure; rich+profile+hybrid. No new event fitting, no selection from test.
All analyses use reused previously inspected panels. Profile support
indicator is an engineering feature, not measured fog. Conventional climate
comparator uses the same sampled night calendar, not external annual BIOCLIM.
A positive increment would support predictive utility on these data only;
negative result is not proof fog is biologically irrelevant. No causal
claims, true annual hours, high-resolution product or ecology release.
