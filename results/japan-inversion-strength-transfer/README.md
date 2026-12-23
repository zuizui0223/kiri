# Frozen inversion strength transfer to Japanese fog
Date: 2026-12-23 (JST). Decision: do not promote correction to production.

## Reproduction
- Profile retrieval: https://github.com/zuizui0223/kiri/actions/runs/51251856493 (36/36 shards successful).
- Evaluation: https://github.com/zuizui0223/kiri/actions/runs/51252048063 (success; artifact japan-strength-results, contains heldout.csv.gz).
- US IGRA strength regression refit with fixed alpha=10 on 193 measurements, 4 sites; no Japanese fog labels used for strength coefficient fitting. Austrian PIANO excluded from fitting.
- 65 fixed sites, 2008 and 2013, 93,881 observations, 314 fog labels, four entire regions held out in turn. Background and sea coefficients reproduced; only the valley hazard coefficient is recalibrated in each training split. Old contiguous inversion depth, wind projection, geometry and inflow fixed. Previous axis scale reproduced to 1e-6.
- Translate common 0–500 m inversion strength to prior contiguous layer strength using a 0.25–4 ratio, only with old depth > 0 and raw common strength >= 0.5 K. Clip predictors to US training range; unbounded and additive-delta variants are sensitivity checks. This is not a direct matched-depth calibration of Japan.

## Findings
Pooled AP/AUC: recalibrated horizontal-lee .01852/.82955; inflow only .02077/.86288; axis2 .01940/.85910; strength ratio .01938/.85906. Macro within-region Spearman rho: .38204, .35315, .34552, .35256 respectively. Corrected pooled rho .30987 vs axis2 .31179. Macro AP vs axis2 .05806594 vs .05803510, effectively unchanged. Within-region rho: Chubu .08469 -> .06176, Hokkaido .61614 -> .61614, Shikoku .63901 -> .63901, Tohoku .04222 -> .09334. All regional AP difference bootstrap intervals vs axis2 straddle zero; station bootstrap 300 draws (272 valid in Shikoku). Additive and unclipped variants do not rescue AP.
Eligibility: 17,792/93,881 observations; 102/314 positives. Outside at least one US training predictor range: 49,863/93,881, 214/314 positives. Chubu eligible 5/35 fog events; Shikoku 0/11. Hence limited intervention coverage and substantial domain shift, not proof that inversion strength has no physical significance. Same repeatedly used regional panel; no new independent Japanese sites; no direct Japanese inversion profile truth. No production or global claim.

Next: assess actual cold-air flux/exit geometry or collect co-located Japanese profiles and fog-event measurements; do not tune further against this panel before external holdout.
