# RF73 — Tsurugisan historical station transfer

2027-01-02 JST. All 16 weather shards and scoring succeeded: https://github.com/zuizui0223/kiri/actions/runs/53253505542 . Artifact `rf73-historic-results`, prediction SHA256 `ba3a87f981ee65c8c2767150afd9e0856a1e4fff66329e117643e21894709d63`.

JMA historical coordinate 33.853333 N, 134.096667 E passed the preset geolocation gate (90m DEM 1883.21 m, documented height 1944.8 m; discrepancy 61.59 m, method 1). NOAA reported coordinate failed (257.30 m discrepancy), so did the alternate publication coordinate (202.16 m). No change to the released v1.2 or RF63. The station was excluded from all fits. 480 ERA5 weather rows (120 per clock for each of 1981–1990 and 1991–2020); May–October 09/15 JST. Historic station labels are NOAA low visibility <1 km (3,570 observations) and saturation + low visibility (3,540); **not a direct present-weather fog label**.

| Arm | 1981–90 features, lowvis MAE (pp) | 1991–2020 features, lowvis MAE (pp) | 1981–90 features, satlowvis MAE (pp) | 1991–2020 features, satlowvis MAE (pp) |
|---|---:|---:|---:|---:|
| v1.2 |1.785|1.785|2.215|2.215|
| Pool prior |1.378|1.466|1.807|1.896|
| Shallow prior |1.418|1.467|1.848|1.896|
| Geometry / multiscale cloud / full persistence fit (tie) |9.739|9.739|9.022|9.022|
| Raw ERA5 cloud contact |14.087|18.671|13.370|17.954|

v1.2 09/15 estimates 34.01/36.52%, historical lowvis 37.53/36.47%. Pool prior with historical features 35.41/37.11%, normal features 35.31/37.18%. Earlier ERA5 cloud contact features 19.17/26.67%, normal 15.83/20.83%, showing a time-period difference in raw contact; the pooled correction's gain remains small and similar across feature periods. All comparisons of v1.2-based scores are cross-period, NOT a matched-period reconstruction.

**Interpretation:** learned negative changes saturate at the fixed correction cap for the mountain summit, and added feature blocks do not rescue them. Avoid universal bias correction. The physical additive prior helps slightly here and more at retrospective Yashima, but worsens Sugadaira and multiple camera mountains. Retain v1.2 / RF63 as-is.

## RF74 follow-up

https://github.com/zuizui0223/kiri/actions/runs/53255046362 . Compare geometry vs physical analog transfer; equal region weights, leave target region out + 80 km buffer, feature support bandwidth derived exclusively from training features. Primary support-weighted local analog shrinks toward v1.2 when matching training support is poor; compare fixed ridge, support-weighted ridge, physical ablations, and a physics-only shallow fallback. Existing RF57/RF63/RF70 comparisons remain frozen, only where prior estimates exist. No held-out outcomes used to select parameters.

New independent field endpoint Rokko Visitor Center at 34.757N, 135.229E, height 800m: 2004 Apr–2005 Mar annual observed fog frequency 18.8%, LWC threshold 0.017 g/m³ corresponding approximately to visibility <1km (Osaka University dissertation, chapter 4, pp44–45, Fig 4.7, https://ir.library.osaka-u.ac.jp/repo/ouka/all/2254/24599_Dissertation.pdf). Annual endpoint only, no invented hourly data. Validate location first; apply warm 09/12/15 correction to yearly v1.2 estimate, using 1991–2020 and 2004 warm meteorology separately. This is an independent literature diagnostic with period mismatch, not a period-matched reconstruction. Sangun summit fog-water collection documented in Fukuoka Prefectural Institute annual reports; no defensible duration denominator identified, so no frequency label.
