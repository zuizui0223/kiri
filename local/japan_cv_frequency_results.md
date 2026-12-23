# Frequency / timing separation: results (2026-12-23)
Primary run 51308509947 success, artifact 17652441694. Corrected attribution 51308905983 success, artifact 17652711661. Earlier attribution 51308772955 invalid (feature overwrite); corrected both-term coefficients independently reproduce primary local-rank coefficients. Do not use earlier artifact.
2022 other-region frequency calibration; 2024 96,728 labels / 182 events, 2025 Jan–Aug24 66,928 / 130. Region-blocked historical predictors fixed. Reused sites and evaluation years; not a fresh spatial test. Retrospective reconciliation to mean predicted probability on observed label support.
| Year | Variant | pooled AP | macro within-region rho | MAE pp |
|---|---|---:|---:|---:|
|2024|raw|.012765|.260338|.396503|
|2024|budget|.012635|.221337|.439917|
|2024|timing-only|.014316|.260338|.396503|
|2024|recalibrated raw|.011026|.260338|.319826|
|2024|contrast only rate|.01184|.34131|.31429|
|2024|both local rank|.014578|.269137|.457183|
|2024|joint|.015286|.269137|.457183|
|2025|raw|.016039|.242499|.389290|
|2025|budget|.014025|.197257|.433535|
|2025|timing-only|.015909|.242499|.389290|
|2025|recalibrated raw|.014543|.242499|.312986|
|2025|contrast only rate|.01656|.30466|.30606|
|2025|both local rank|.022041|.419424|.324961|
|2025|joint|.022064|.419424|.324961|

Joint vs calibrated baseline pooled AP 2025 paired station 95% interval [.000348,.020526], 2024 [-.001505,.010300]. Joint adds no clear within-site detection gain in 2025 (within-site AP .145995 vs .146010); gains mostly across station prevalence, not event mechanism improvement. Timing-only vs raw pooled AP difference 2024 [.000303,.004772], 2025 [-.001189,.000793]. Within-site AP intervals include zero both years.
Attribution: contrast-only has consistently better point estimates for all-site pooled AP, macro rank and MAE than rate baseline on 2024/25, but 2024 AP below uncalibrated raw. All four training folds give negative contrast coefficient with both predictors; broad basin coefficient positive. Both gives higher pooled AP, but 2024 MAE worsens. No-north both macro rho .19218/.39256 vs .18045/.15667; 2025 95% stratified bootstrap interval [-.07605,.57181]. All-site contrast-only rank difference 2024 [-.06336,.30961], 2025 [-.13033,.37909]; all-site both 2025 [-.08183,.42616]. No rank or MAE improvement statistically resolved. Within eligible valleys contrast-only macro rho negative in both years; both 2025 eligible MAE .19616 vs .27371 and rho .23752 vs -.02785, but 2024 not consistent. Eligible group includes non-valley coastal sites.
Decision: freeze candidates contrast-only (parsimonious) and both-rate (higher AP) without adopting either. Next test independent regions/sites and independent observation years, frozen coefficients and compare calibrated raw and horizontal advection/lee. Frequency centering on full mean predictions can be used for climatology, not a realtime claim. 90m raster accuracy unverified, physical correction is a negative statistical predictor rather than evidence of cold-air mechanism. Current test uses fixed historical humidity/dawn probabilities not direct horizontal-advection/lee comparison.
