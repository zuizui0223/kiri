# RF74 — support-weighted local transfer, independent Rokko

2027-01-02 JST. No change to published v1.2 or RF63. RF74 original run: https://github.com/zuizui0223/kiri/actions/runs/53255046362 . The core scorer initially failed on a Boolean mask precedence error; this was corrected without altering any fitted model or outcome. Corrected core and JMA audit succeeded: https://github.com/zuizui0223/kiri/actions/runs/53255179938 . Artifact `rf74-core-results`. Primary predeclared arm: `support_analog_full`, comparator `support_analog_geo`.

Region-equal training weights, held region excluded with 80 km buffer. Analog support bandwidth uses only training feature distances, never target labels. Support applied to capped ridge and regional kernel-weighted residuals, falling back to v1.2 as support declines. Existing RF57/RF63/RF70 values are never refitted; predictions unavailable for certain sites remain missing. 108 protected groups unchanged.

## Confirmed core outcomes (MAE, pp)

| held cohort, camera + lowvis training unless specified | v1.2 | RF63 | RF70 | RF72 full | RF74 geometry analog | RF74 full analog | RF74 full without cooling block |
|---|---:|---:|---:|---:|---:|---:|---:|
| RF70 4 camera regions |9.228|4.522|3.877|4.487|4.763|5.073|4.965|
| RF70 camera-only training |9.228|4.522|3.877|4.392|5.064|4.998|5.077|
| Rausu |12.652|NA|NA|8.984|8.740|11.755|9.558|
| 6 point lowvis stations |1.388|1.780|NA|1.478|0.969|0.940|0.888|
| same 6 station saturated-lowvis |1.454|1.729|NA|1.448|0.962|0.928|0.872|
| Yashima retrospective |16.000|21.668|22.960|21.042|22.083|19.118|22.100|
| Tsurugi historical features, lowvis |1.785|NA|NA|9.739|8.608|8.807|8.606|
| Tsurugi 1991–2020 features, lowvis |1.785|NA|NA|9.739|8.608|8.914|8.752|
| Sugadaira annual dry, distinct endpoint |0.560|NA|NA|0.455|0.492|0.500|0.493|

For point lowvis stations the support-gated full analog improved relative to baseline and frozen RF63 on these six (1.388 → 0.940 pp; RF63 1.780). Geometry only nearly as good (0.969); dropping the explicitly named cooling block further decreases error (0.888, exploratory). This is feature-block sensitivity, NOT causal attribution; persistence features may still encode cooling. Camera-only full analog 4.998 vs geometry 5.064 on legacy 4 mountain regions; mixed-training full analog worse than geometry. Retain RF70/RF63 results where they exist. Rausu physical full analog underperforms the simpler geometry analog.

Tsurugi demonstrates why support-weighted extrapolation alone is insufficient: full support high (0.884 historical, 0.897 normal for mixed fit), all full ridge raw shifts hit the cap, yet observed point frequency does not require the camera-like negative bias correction. RF72 physics-only pool prior is much better (1.378 pp historical). Yashima also better with fixed shallow prior (13.034 pp). These are retrospective and different endpoints.

## New independent site

Rokko Visitor Center 34.757N 135.229E, elevation 800 m, DEM center 791.26 m (error 8.74 m), method=1, protected-camera distance 155.8 km; site location passed. Annual v1.2 12.79%, observed 18.8% (LWC ≥0.017 g m−3, approximate visibility <1 km), observation period 2004/4–2005/3. Source Osaka University dissertation https://ir.library.osaka-u.ac.jp/repo/ouka/all/2254/24599_Dissertation.pdf , chapter 4 pp44–45, Fig 4.7; site also described in Katata et al. (2011) https://doi.org/10.1029/2010JD015552 . Normal and 2004 warm 09/12/15 weather evaluated separately. Annual correction prototype changes only warm hours; not an exact period-matched reconstruction. RF74 Rokko scoring ongoing at documentation time.

## New evidence audit

42 JMA archival hourly pages requested across predetermined dates for Tsurugi, Ibuki, Tsukuba; 42 HTTP 200, 28 parseable hourly tables. Explicit numerical visibility: 6 values for Tsurugi (1990); none for Ibuki; Tsukuba had no hourly tables at tested endpoint. Automatic fog-degree records (1995 and 2000 Tsurugi/Ibuki) exist, but official conversion to visibility was not established, so not used as fog labels. This is an availability probe, not a valid frequency dataset.

Fukuoka prefectural reports document Sangun summit fog-water sampling in 1991–1997 (e.g. https://www.fihes.pref.fukuoka.jp/nenpoh/np22/nenpoh22.pdf and https://www.fihes.pref.fukuoka.jp/files/FreepageDocuments/0c591926-8585-4b91-ab92-e4da986d016d/nenpoh24.pdf ). No reliable total observing-time denominator found. No proxy labels fabricated.

## Next stage RF75

https://github.com/zuizui0223/kiri/actions/runs/53255451842 . Frozen before Rokko correction results. Separate camera elevation-band training from point observation training. Compare mixed analog against same-protocol analog and geometry/full feature blocks; hard and smooth support guards based on elevation range of matching-protocol training observations (no target outcomes). The map itself is a regular grid, not a camera band, hence point and band effects are diagnosed separately rather than interpreting an observation method as a physical microclimate predictor. Retain published data.
