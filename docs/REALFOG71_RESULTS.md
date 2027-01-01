# RF71 — Results (2027-01-02 JST)

[Successful Actions run 53157618106](https://github.com/zuizui0223/kiri/actions/runs/53157618106); final artifact 18408313891. Fixed RF63 source and public v1.2 remain unchanged. All 24 ERA5 shards completed; all 22,800 expected group-time rows matched, no duplicates. RF71 froze predictions with SHA256 31f701e19ebeb5249d6db1e6b1983232ab12c448bcfd47e1a4928c1e80e9cc93. NOAA 178/180 station-year files acquired, 6 sites × 3 clocks, 79,824 valid visibility hours, 79,266 paired humidity/visibility hours. 36 endpoint-specific labels. 171 camera groups, 108 protected camera groups unchanged, 1 exact Yashima holdout. See [design](REALFOG71_DESIGN.md).

## Equal-region MAE (percentage points, matched cohorts)

| Arm / training | Four RF70 eligible mountains | Rausu | 6 NOAA low visibility | 6 NOAA saturated low visibility | Yashima 09 JST May-Oct |
|---|---:|---:|---:|---:|---:|
| v1.2 | 9.228 | 12.652 | 1.388 | 1.454 | 16.000 |
| RF57 frozen | 4.930 | NA | 1.941 | 1.890 | 22.960 |
| RF63 frozen | 4.522 | NA | 1.780 | 1.729 | 21.668 |
| RF70 frozen physical gate | 3.877 | NA | NA | NA | 22.960 |
| Camera-only geometry | 4.240 | 8.984 | 1.624 | 1.562 | 22.960 |
| Camera-only cloud + geometry | 4.328 | 8.984 | 1.624 | 1.562 | 22.960 |
| Camera-only surface + cloud + geometry | 4.357 | 8.984 | 1.606 | 1.543 | 22.960 |
| Camera-only cooling + cloud + geometry | 4.588 | 8.984 | 1.246 | 1.216 | 22.251 |
| Camera-only surface + cooling, no interactions | 4.619 | 8.984 | 1.234 | 1.203 | 22.622 |
| Camera-only full regime | 4.621 | 8.984 | 1.141 | 1.110 | 22.767 |
| Camera-only regime minus cloud | 4.453 | 8.984 | 1.206 | 1.175 | 22.598 |
| Camera+NOAA geometry | 4.396 | 8.676 | 1.146 | 1.118 | 22.960 |
| Camera+NOAA cloud + geometry | 4.391 | 8.548 | 1.140 | 1.109 | 22.960 |
| Camera+NOAA full regime | 4.337 | 8.981 | 1.439 | 1.408 | 21.678 |
| Camera+NOAA regime minus cloud | 4.279 | 9.032 | 1.364 | 1.333 | 21.384 |
| Camera+NOAA RF63 soft regime gate | 4.534 | NA | 1.642 | 1.591 | 21.648 |
| Fixed 25% cloud-contact prior | 6.523 | 8.715 | 1.291 | 1.390 | 16.355 |
| Fixed 25% nonoverlapping shallow saturation prior | 9.588 | 13.441 | 1.909 | 1.976 | 15.296 |
| Fixed 25% cloud+shallow union prior | 6.851 | 9.744 | 1.845 | 1.947 | 15.651 |

Fixed RF70 is strongest on its four previously examined eligible camera mountains. No RF71 arm improves simultaneously versus RF70 on those mountains, v1.2 on the six stations, and v1.2 at Yashima. Camera-only cooling block lowers station MAE by 0.378 pp vs cloud geometry; full regime further lowers it to 1.141 pp (17.8% lower than v1.2, 35.9% lower than RF63), also on saturated visibility (1.110 vs 1.454 pp). This is a distinct endpoint; not direct fog validation and not causal attribution. In the mixed station/camera fit, geometry alone reaches 1.146 pp and cloud+geometry 1.140 pp, while adding full regime degrades station MAE to 1.439 pp. The gain is thus not consistently attributable to cooling/surface terms; shared endpoint calibration and regional composition matter.

At Tateyama (Northern-Alps), RF70, mixed full regime and geometry all give 3.43 pp vs 4.57 v1.2; direct union prior yields 1.57 pp but degrades most other mountains and stations. At Unzendake the mixed cloud/geometry model improves 3.46 → 2.63 pp; Nikko 5.30 RF63 → 2.39 pp but not 2.00 v1.2. At Kawaguchiko mixed full regime worsens 1.77 v1.2 → 2.50 pp.

## Yashima failure and what it means

Observed 29.920% (warm 09 JST), v1.2 13.920%, RF63 8.252%, RF70 6.960%. Direct native cloud contact 12.5%, pressure-profile smooth saturation 13.73%, near-surface smooth saturation 5.56%, nonoverlapping shallow proxy 2.82%, dawn moisture/calm proximity proxy 0.1851, cooling-weighted proxy 0.1335, radiation-weighted proxy 0.0820. These are not actual fog frequencies except the observed one. Fixed positive shallow prior raises the prediction only 0.705 pp to 14.625%, still 15.296 pp too low. 5 km relative terrain position at Yashima is positive (+0.346): low-position gate is small, even though the site is a plateau/wetland. Adding overnight cooling alone and training on low-visibility stations does not resolve the local high fog-frequency regime. The model's coarse ERA surface saturation and terrain proxy do not estimate the required phenomenon adequately; absence of evidence for the mechanism is not evidence that radiative fog is absent.

## Decision and next stage

Do not promote RF71 nationally, change RF63, or modify v1.2. Preserve RF70 promising camera-only experimental result and the positive, endpoint-specific NOAA station signal. A new high-fog plateau/wetland cohort is needed — direct observations of morning fog/visibility, paired dewpoint, wind and surface temperature where available — not more low-fog valley sites alone. Distinguish plateau flatness/local depressions/closure at finer and multiple DEM scales from mountain-relative position, and physically distinguish shallow near-ground saturation persistence from elevated cloud contact. Freeze candidate and training region list before assessing new site outcomes. New-source central Kyushu/Sobo-Katamuki station/camera evidence remains unresolved; no claim of successful transfer there. Current camera/NOAA sites previously examined; this is a retrospective development test, not prospective blind validation. No future-night or winter extrapolation.
