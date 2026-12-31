# RF33–RF34 results: seasonal and mechanism-specific held-out validation

2026-12-31 JST. [RF33](https://github.com/zuizui0223/kiri/actions/runs/52888358731), [RF34a independent source extraction](https://github.com/zuizui0223/kiri/actions/runs/52902485160), [RF34](https://github.com/zuizui0223/kiri/actions/runs/52903114650) completed successfully. Official v1.2 and the 1,789 corrected cells remain unchanged. The v1.1/v1.2 archive hashes and unchanged monthly pixels were verified. No new production map.

## RF33: full 2019 Oyama day grid and original holdouts

Complete 2,920 Oyama, 1,040 Akagi survey-window time samples; 55,440 camera-band/weather rows. Seven training camera regions, with fixed external sites and 75 km exclusions. Same-fold ridge alpha=4 comparison (percentage point MAE, primary independent camera-only protocol):

| Held-out site / panel | Elevation refit | Physics | Season physics |
|---|---:|---:|---:|
| Akagi survey-period pooled | 7.42 | 10.83 | 11.58 |
| Tateyama warm daytime bands | 5.77 | **2.49** | 2.75 |
| Hiuchi warm daytime bands | 5.69 | 7.71 | 7.43 |
| Hiuchigatake warm daytime bands | 3.37 | 3.97 | 3.88 |
| Oyama 2019 quarter-hour 32 conditions | 10.07 | 9.32 | 9.78 |

Four non-Oyama target-site macro MAE 5.57 (elevation) vs 6.25 (physics) vs 6.41 (season physics). The more flexible alpha=1 model does not consistently improve, either. In Oyama, the autumn quarter improves from 21.04 to 16.90 pp (physics alpha4), but remains poorly predicted. At fixed alpha4, removing inversion from the season physics model worsens Tateyama by 2.58 pp and improves Akagi by 4.57 pp. This is evidence of heterogeneous predictive contribution, not a causal estimate.

## RF34a: new temporal ground truth from existing untouched Akagi source

[Umeda et al., *Acid fog monitoring at Mt. Akagi from 2009 to 2016*, published report](https://www.pref.gunma.jp/uploaded/attachment/44894.pdf), PDF p.3 / printed p.42, Fig. 3 and Fig. 4. PDF SHA-256 e7204c4611c03d50d38f9446489cfc4049d4ae79e3af34cd846e13dc2be5e0bd. Extracted original vector polyline data from figure 3 (2009–2016; May–Nov; 2014 May missing) and rectangle bar data from figure 4 (24 hourly mean observed fog hours), independent of predictions. Hour bars sum to 682.65 hours/year, agreeing with table 1 mean 681.48 within 1.17 hours (0.17%). Saved separately in data/realfog34_akagi_2009_2016_monthly_digitized.csv and data/realfog34_akagi_2009_2016_hourly_digitized.csv. Extraction script uses source figure geometry and validates year/month/path ordering. Values approximate due to original plot representation; these are event hours, not hourly visibility.

## RF34: new independent temporal label panels

From old photo-date file, split warm daylight bands into May–June, July–August, September–October, all 3 phases with >=15 frames per phase, same geometry/band/hour. 234 external camera-phase rows, 55 independent observed Akagi month-year rates and 24-hour bars compared at eight centered 3-hour bins. New labels never fit in external mountain model; sites were previously inspected on their pooled aggregates. Camera base is a reconstructed monthly-hour baseline using observed exposure weights and published monthly all-hour and warm hourly layers; not an actual released month-hour layer. Same baseline across models, anchored exactly to the original warm-hour average. Core Akagi weather is the same RF33 sampled survey calendar; RF33 quarter-hour shifts were also re-aggregated at month-hour support, so the new pooled values can differ from RF33's original quarter-hour pooled outputs.

LOMO on the seven training regions only selected alpha=12 seasonal elevation + inversion. Primary selection and elevation-only both alpha=12; no external tuning.

| Three camera held-out sites | Baseline | Elevation only | Season elevation | Selected inversion | Full regime model |
|---|---:|---:|---:|---:|---:|
| Tateyama | 4.87 | 4.39 | 4.20 | 3.84 | 3.57 |
| Hiuchi | 13.46 | 8.82 | 8.24 | 8.49 | 8.62 |
| Hiuchigatake | 8.51 | 6.19 | 6.11 | 6.11 | 6.23 |
| Equal-site macro | 8.95 | 6.46 | 6.18 | 6.14 | 6.14 |

The absolute selected model improvement over elevation (0.32 pp macro) is small relative to season-only (0.04 pp macro). Full-regime absolute and within-band/hour centered MAE similar. Tateyama camera-only inner-selected elevation and inversion: May–Jun 3.26->3.31; Jul–Aug 4.19->4.06; Sep–Oct 5.72->4.14; fall baseline 2.75 remains better. Strong benefit in fall relative to elevation correction does not imply improvement over release reference for every season.

## Direct block ablation (same alpha=4; all other blocks retained)

| Target and common observations | 90m elevation | Full regime | Remove inversion | Remove cloud persistence | Remove moisture transport |
|---|---:|---:|---:|---:|---:|
| Tateyama phases 81 cells, MAE pp | 6.27 | 5.07 | 7.13 | 4.08 | 6.02 |
| Akagi 55 month-years, MAE pp | 12.52 | 13.69 | 11.48 | 14.76 | 13.60 |
| Akagi monthly climatology, MAE pp | 8.68 | 10.21 | 7.41 | 11.50 | 10.09 |
| Akagi 8 diurnal bins, MAE hours/year | 15.12 | 18.19 | 12.73 | 20.74 | 17.93 |

- Inversion block: positive predictive contribution in Tateyama (remove increases 2.06 pp) but negative at Akagi (remove decreases 2.21 pp).
- Persistence/relative cloud position: positive predictive contribution at Akagi (remove increases 1.07 pp), negative Tateyama (remove decreases 0.99 pp). This block includes contact and geometry as well as persistence, so cannot attribute specifically to duration alone.
- Moisture transport: useful at Tateyama (+0.95 pp removal); small negative effect at Akagi (-0.09 pp).
- Radiation: daylight-only camera training has no nighttime LW variation. After adding Oyama development data, removing radiation changes Akagi 55-month MAE +0.08 pp and hourly absolute error +0.22 h/year; relative diurnal shape removal improves 0.45% of mean. No robust night benefit; measured centered-bin nighttime/daytime ratio 2.39, RF33 full season physics camera-only 1.55 and Oyama-development 1.50. 
- All ablations are correlated predictor blocks; not causal attribution. High Tateyama bands average 2,766 m and within-cell SD 72 m, Akagi is ~1,500 m with within-cell SD 29 m, but only a few mountains: altitude/physical regime dependency plausible, not yet independently established.

## Decision

Do not change v1.2. Seasonal camera model helps locally (especially Tateyama), not a unified all-mountain solution. The strongest next hypothesis is a physically constrained regime-dependent inversion/persistence gate; compare against both the fixed release and purely subgrid elevation, select strength using training-only mountain cross-validation, and obtain additional high-altitude/low-altitude validation mountains. Improve Akagi temporal weather representativeness (RF33 has two sampled days per survey month), before selecting on apparent monthly benefit. Results artifacts preserve all predictions, phase-specific errors, month-year errors, diurnal profiles and CV scores. 
