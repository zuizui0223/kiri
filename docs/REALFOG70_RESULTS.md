# RF70 — strictly protected physical transfer and Yashima ERA5

Research branch only. No product changes. Published RealFog Japan v1.2 and its correction mask remain untouched. RF63 SHA256 verified against the immutable RF69 output: `d6e24f376358940179cc49c6aaa7ed77cdba798f18ac56e7335a4430978c4f80`. [CI run 53154206049](https://github.com/zuizui0223/kiri/actions/runs/53154206049).

## Correct interpretation of the RF69 diagnostic

RF33 camera geometry records show that the four RF69 naturally sparse-lichen camera regions (Aso, Daisen-Hiruzen, Kirishima, Yakushima) all have protected_weight=1 and are ineligible under the conservative RF31/RF33 mask. RF69 explicitly did not reconstruct camera protection; its finding of degradation is a diagnostic, **not a test of actual eligible map changes**. RF70 uses the existing RF33 strict protection field for both new and baseline arms. For protected groups all candidate probabilities equal v1.2 exactly. Do not reinterpret RF69 as evidence of failed transfer to uncorrected central Kyushu.

## Camera comparisons

The RF63 cohort of 213 camera groups / 30,635 labels in five regions remains unchanged. Merge identical v1.2 baseline and RF33 1991–2020 May–Oct daytime physical summary by camera, band, hour. The strictly eligible subset is 105 groups / 7,910 labels from four regions (Bandai, Hiuchi, Hiuchigatake, Tateyama); 108 other groups are protected. Fit separate research arms with equal region weights, fixed ridge alpha=4, 80 km buffer, no target-region labels in model fitting. Only two or three training regions are available per primary held-out fold, so no nested hyperparameter optimization is claimed. The full RF63 cohort is a distinct training sensitivity. Current outcomes and camera cohorts have been examined in prior stages; not a prospective blind test.

All fitted corrections bounded ±8 pp (and 50% of distance to 0/1). Physics: native/coarse elevation and sub-grid spread; ERA5 cloud-contact fraction, base/top gap, 9 h contact persistence proxy, full-cell native distribution contact/persistence, inversion strength/occurrence, and water vapor transport (surface–700 hPa integrated flux and local moisture × wind speed). No night-radiation term, because this camera support is May–Oct daytime. The physics-gated RF63 arm adds only the smaller of 25% of the physical correction magnitude or original RF63 adjustment when directions agree; no new biological fit enters that gate. The separate physics_bio25 arm fits an attenuated nuisance-adjusted biological term and blends 25% of its incremental prediction. Additional contact-prior and consensus sensitivities were specified after examining preliminary local diagnostics and before CI, not independent hypotheses.

| Arm | Equal eligible-region MAE pp |
|---|---:|
| v1.2 | 9.228 |
| RF57 (same protection) | 4.930 |
| RF63 (same protection) | 4.522 |
| Bias only | 4.235 |
| Elevation/geometry | 4.235 |
| Contact + geometry | 4.589 |
| Inversion + geometry | 4.235 |
| Transport + geometry | 4.324 |
| All physics | 4.420 |
| All physics minus contact block | 4.347 |
| All physics minus inversion block | 4.456 |
| All physics minus transport block | 4.521 |
| Physics + attenuated fitted biology | 4.418 |
| **Physics gate with frozen RF63** | **3.877** |
| Contact-proxy consensus gate | 4.417 |
| Native-contact delta × 0.25 | 9.270 |
| Direct contact difference × 0.25 | 6.523 |

| Eligible mountain | v1.2 | RF57 | RF63 | Geometry/bias only | All physics | Gated RF63 |
|---|---:|---:|---:|---:|---:|---:|
| Bandai | 10.71 | 3.67 | 3.67 | 3.67 | 4.11 | 2.91 |
| Hiuchi | 12.55 | 6.79 | 6.79 | 6.79 | 6.79 | 6.06 |
| Hiuchigatake | 9.09 | 4.69 | 3.05 | 3.05 | 3.35 | 3.11 |
| Tateyama | 4.57 | 4.57 | 4.58 | 3.43 | 3.43 | 3.43 |

Gated RF63 improves diagnosed eligible-region MAE 14.3% versus RF63, 8.4% versus simple geometry/bias. However, both geometry and intercept-only are identical (corrections saturate the cap in these folds); the pure physics model is weaker than the intercept-only arm. Ablating transport increases loss 0.10 pp and inversion 0.04 pp, while removing the contact block decreases loss 0.07 pp. These small contrasts do not establish a unique causal attribution. The primary result is **protected-domain residual sign and modest gate improvement**, not a universal weather-driven physical correction. Rausu (66 eligible camera bands, >835 km from RF63 training cameras; outside RF48 intersection) physical-only v1.2 MAE 12.65 pp, simple bias/elevation 8.98, physics 8.98, contact-consensus gate 7.76. Rausu lacks a matched frozen RF57/RF63 biological arm in this test; not a fair biological comparator. It is shared RF33 camera evidence, not a new acquisition.

## Further source lead (not added as 09 JST labels)

- Fujioka & Sugimoto (2022), [IoT 百葉箱を活用した八ヶ岳麓における霧の発現観測](https://koara.lib.keio.ac.jp/xoonips/modules/xoonips/download.php/AN10079809-20221030-0001.pdf?file_id=168808), 2019-12-01 to 2020-11-30, 1500 m, 366 days, by-hour daytime images with 1 km horizon criterion. 175 days with fog, 41 full-day fog days (Table 1); monthly days & occurrence types published, not a numeric hourly denominator-complete series. [Official facility location](https://www.fujisawa-yatsugatake.com/access/index.html) establishes facility, not exact historical camera coordinate. Avoid deriving exact annual hour frequency from daily any-fog counts. Raw series publication not identified.
- Hosoda & Taguchi (2012), [長野県霧ヶ峰高原における霧の発現](https://doi.org/10.15002/00011638), camera observations near Yashimagahara, 1660 m, 2006–07 and 2009, warm months and morning/evening prevalence. This is related geography, possibly the same observers/station; not an additional independent mountain. Reported fog days not equivalent to clock-specific frequency.
- Haruna 1994–98 (RF65): identified facility as former Sumida Haruna Kogen Gakuen in [conference report](https://dl.ndl.go.jp/view/prepareDownload?contentNo=1&itemId=info%3Andljp%2Fpid%2F10490284), closed October 2003 ([municipal education report](https://www.city.sumida.lg.jp/kosodate_kyouiku/kyouiku/kyoikuiinkai/kyouikugaiyou.files/R6gaiyou_kouhan.pdf)). Exact old sensor point remains unresolved. Do not substitute the unrelated Itabashi Haruna Rinkan Gakuen.
- Central Kyushu: no new standardized fog time series found; forest RH and published fog-water deposition are different endpoints. Need raw direct observation rather than converting RH or occurrence reports into ground-fog labels.

## RF70 independent-station outcome — Yashima, Kirigamine

All 15 jobs completed successfully, including all 12 weather partitions. `rf70-target-prepared` verifies method=1 and absence from the prior protected 5 km camera neighborhoods. Native Copernicus GLO90 tile (N36 E138, hash in artifact) has 36 actual sampling centers inside exact released 500 m cell: mean 1619.29 m, SD 45.89 m, min/max 1513.40/1669.42 m. Station 1656 m; frozen release DEM 1609.94 m. All 120 original RF33 09 JST May–Oct 1991–2020 ERA5 slots and previous 3/6/9 h contact histories obtained with no target-observation fit. Primary unprotected training after spatial buffer: 78 groups, 4,598 labels, three regions (Bandai, Hiuchi, Hiuchigatake); exclude the Northern Alps within 80 km. RF68B exact coordinates' label period is 2008–2020 (not the full normal), an independent station outcome but already examined before RF70. No new winter model from warm daytime training; novel RF70 arms retain v1.2 in Nov–Apr.

| Arm | May–Oct 09 JST prediction | Warm AE pp | Equal warm/cold MAE pp |
|---|---:|---:|---:|
| Actual weather (13 years, 2,358 valid reports) | 29.9205% | — | — |
| v1.2 | 13.92% | 16.00 | 9.39 |
| RF57 frozen | 6.96% | 22.96 | 15.28 |
| RF63 frozen | 8.25% | 21.67 | 14.64 |
| Bias-only / geometry / all physics / gated RF63 | 6.96% | 22.96 | 12.87 |
| Direct contact prior 25% | 13.565% | 16.36 | 9.56 |
| Local native–coarse contact delta 25% | 14.128% | 15.79 | 9.28 |
| Physics consensus gate | 6.96% | 22.96 | 12.87 |

The equal-season RF70 error can look lower than RF63 **because RF70 abstains in winter**, not because its warm correction is more accurate. On the actual corrected May–Oct window the gated arm fails versus both v1.2 and RF63. Nearly all trained arms hit the relative negative cap. Independent 09 JST native-layer contact proxy = 12.50%, full native-cell contact = 12.64%, native minus coarse contact = +0.833 pp; average 9 h persistence proxy 0.625 h; inversion occurrence 7.5%; surface–700 hPa moisture flux 62.91 kg m^-1 s^-1. The layer proxy is itself below the measured local fog 29.92%; these two measurements are not identical observables. Small local native-height adjustment improves only 0.21 pp (warm) and is not a general solution (degrades the four camera regions). This shows the critical problem is not simply combining more biological traits or adjusting elevation: a pressure-level cloud layer does not capture enough local morning fog at this plateau site; the transferred mountain residual has the wrong direction there. Nighttime cooling/near-surface saturation, valley/plateau microclimate and thin cloud/near-ground fog are priorities, not established causal explanations.

**Decision:** no RF70 national product adoption. Keep RF63 and the release fixed. Use high-elevation unprotected camera gains as promising regional research evidence, but acquire paired low-level moisture/profile and direct fog observations in independent plateau/valley and Kyushu regions to learn a physically supported sign switch. Do not claim terrain-only, biological or physical correction robustly improves all withheld mountains. All 120 weather rows and exact frozen predictions are included in `rf70-yashima-results`.

