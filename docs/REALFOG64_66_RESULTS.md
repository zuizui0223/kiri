# RF64–66: frozen RF63 independent mountain observations and support audit

2027-01-01 JST. Research branch only. **The published RealFog Japan v1.2 is unchanged.** RF57 (RF54 direction-nested correction + relative cap) and RF63 (regularized joint fern/lichen + intercept, frozen algorithm) use the immutable RF48/RF53 camera cohort (213 grouped observations, 30,635 labels, five regions). Exact source hashes and predicted monthly values are stored before weather acquisition or comparison. Protected v1.2 method != 1 cells cannot be adjusted. No target-weather observations used for fitting; no interpolation of missing atlas cells.

## RF64: NOAA archival station search
- [Run 53144537965](https://github.com/zuizui0223/kiri/actions/runs/53144537965), success.
- Japanese stations at least 400 m (300 m for pre-fixed central Kyushu and Akagi sectors), with 10+ years of 1991–2020 metadata overlap or 3+ years 2021–25. 16 candidates; 8 new point locations, 5 geographically separated (40 km from prior RF55 points and >80 km from camera grids). **No additional candidate in the targeted Kyushu/Akagi sectors.**
- Zero supported RF63 new stations. Five stations outside the product's eligible terrain or method, and some fail DEM agreement or exact atlas support; Fukuoka/Sefurisan is method 1 and height-aligned, but lacks the RF38 prepared grid. Only that station passed the raster/height gate for retrieval. 15 archive-years attempted, 6 HTTP 200; no month with enough valid 3-hour observations. The archive does not provide a scored independent RF63 comparison.
- NOAA visibility <1 km, near-saturated low visibility, and explicit present-weather fog plus low visibility were specified separately. No qualifying results, and no zero imputation.

## RF65: published independent direct fog measurements
- [Run 53144799561](https://github.com/zuizui0223/kiri/actions/runs/53144799561), success.
- Rokko (800 m, exact 34°45′24″N, 135°13′45″E), fog sensor/LWC observations Jan–Mar 2005: 5.1%, 11.5%, 15.6%. Source: [JSME Environmental Engineering Symposium 2007, sections 3.2 and 4.2](https://www.jstage.jst.go.jp/article/jsmeenv/2007.17/0/2007.17_386/_pdf). Strict new region relative to RF55/RF63 cameras. No RF38 grid support.
- Akagi / Haruna 1994–1998: [dissertation Table 6-1](https://ynu.repo.nii.ac.jp/record/4874/files/12251538-01.pdf), Akagi 15.7% (2777h31min / 17717h05min); Haruna 10.1% (1451h27min / 14428h39min). [Four-year conference study, Table 1 and Methods](https://dl.ndl.go.jp/view/prepareDownload?contentNo=1&itemId=info%3Andljp%2Fpid%2F10490284) describes approximate visit-center (~1400 m) and school (~1200 m) sites. Dissertation says ~1500 m for Akagi, so two candidate anchors (visitor center and earlier RF55 site) are sensitivity only; not two independent observations. Haruna is recorded but no precise georeference identified, not scored. Actual monthly observation uptime unknown; day-weighted May–Nov climatological proxy and May–Oct sensitivity, not strict same-period comparisons.
- Rokko and both Akagi anchors are method 1, within 150 m DEM tolerance, but have no eligible RF38 grid. Fixed RF57 and RF63 fall back to v1.2 in each case.

| Site/window | Observed | v1.2 | RF57 | RF63 | MAE pp (all) |
|---|---:|---:|---:|---:|---:|
| Rokko Jan 2005 | 5.1% | 9.62% | 9.62% | 9.62% | 4.52 |
| Rokko Feb 2005 | 11.5% | 9.14% | 9.14% | 9.14% | 2.36 |
| Rokko Mar 2005 | 15.6% | 10.65% | 10.65% | 10.65% | 4.95 |
| Rokko 3-month mean MAE | — | 3.94 pp | 3.94 pp | 3.94 pp | 3.94 |
| Akagi May–Nov visitor anchor | 15.7% | 26.70% | 26.70% | 26.70% | 11.00 |
| Akagi May–Nov RF55 anchor | 15.7% | 30.25% | 30.25% | 30.25% | 14.55 |

## Target-area evidence search
- [Kyushu University Miyazaki forest research sites](https://www.forest.kyushu-u.ac.jp/miyazaki/sites/) and [2016 workshop report](https://www.forest.kyushu-u.ac.jp/pdf/workshop18/20160113program.pdf) describe actual RH, temperature, radiation, wind and rain sensors at the Shiiba office, Sanpōdake and Yatate (about 1000 m for latter two); no openly downloadable hourly fog/visibility series identified. RH is not direct fog. A request to the owner or long-term monitoring at the target ridge is needed. No direct standardized historical Sobo/Katamuki series identified; opportunistic hiking photos are not denominator-complete climatology.
- Rokko separate 1999 study ([J-STAGE](https://www.jstage.jst.go.jp/article/sesj1988/12/4/12_4_399/_article/-char/ja/)) reports annual fog range 11.5–15.5% but not added as a site-month label without full period/site allocation.
- No new official release, no retuning. Improvement in previously unused regions remains **undetermined** because none of these new observed locations can receive the frozen correction. RF66 diagnoses why the source geography was excluded, not a new model.

## RF66: cause of missing support
[Run 53145076129](https://github.com/zuizui0223/kiri/actions/runs/53145076129), success. Reproduced all 251 original RF38 prepared grids exactly from 739 raw mountain/atlas grids. The RF37/RF38 rule requires 30% or more land above 600 m, at least 30 mountain pixels, 50 recorded specimens, and complete environmental features.

| Target | Mountain land fraction | Atlas specimen abundance | Recorded filmy taxa | Original prepared support |
|---|---:|---:|---:|---|
| Rokko | 7.50% | 222 | 4 | excluded solely by mountain-area threshold |
| Akagi (both anchors) | 24.14% | 209 | 1 | excluded solely by mountain-area threshold |
| Sobo | 67.56% | 305 | 7 | present |
| Katamuki / Okue (same 20 km cell) | 47.99% | 477 | 9 | present |
| Kunimi | 69.42% | 396 | 8 | present |
| Ichifusa | 68.94% | 667 | 9 | present |
| Eshiro/Tsuno | 91.95% | 524 | 7 | present |
| Morotsuka | 55.18% | 509 | 6 | present |

The GSI summit check uses [official GSI mountain coordinates](https://cyberjapandata.gsi.go.jp/3d/mountain/mountain.html), not observation labels. Raw data exist for Rokko and Akagi; missing prepared grid is a coverage restriction, not missing specimens. Central Kyushu has adequate **fern atlas** support; lichen trait and 500 m pixel eligibility remain to be checked, and direct fog/visibility labels are still missing. Next experiment should preserve RF63 and compare a separately identified out-of-support feature-extension variant, without re-fitting its camera correction on these target labels; validate any relaxation on fresh independent direct observations. Do not claim RF63 itself improved the new mountain regions.

