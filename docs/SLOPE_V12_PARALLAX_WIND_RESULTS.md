# V1.2: parallax and directional terrain in Japan — preliminary research, not a release

## Completed run
[51794974240](https://github.com/zuizui0223/kiri/actions/runs/51794974240), artifact pw-factorial-validation (17852123146). Matched 12 sampled months (June–November, two per calendar month) from 2023–2025, nominal 10:30 JST.
Same common support, 2-degree spatial groups held out, Sentinel-2 reference; wind correction fits Ridge in the remaining regions. Geographic block bootstrap.

| Metric | n cells | Baseline | Parallax | Directional terrain | Both |
|---|---:|---:|---:|---:|---:|
| Elevation residual | 73 | 0.55744 | 0.58197 | 0.60567 | 0.61539 |
| Local 2.5 km residual | 72 | 0.25415 | 0.25476 | 0.25764 | 0.25861 |

Both minus baseline: elevation-residual r +0.05795 (95% block bootstrap +0.04347 to +0.07455, 68/73 wins); local r +0.00446 (-0.00850 to +0.01638, 38/72 wins). No claim of improved effective spatial resolution; do not replace the published V1.1.

## Next independent sensor audit (fixed before viewing Landsat scores)
Use original four nested arms on the same held-out geographic blocks and one new local-only model: high-pass directional relief at 0.5, 1, 2.5 and 5 km, Ridge trained on the high-pass residual of the combined predictor using Sentinel-2 only. Landsat reference from 13 earlier mountains and four original product holdout mountains (Tanzawa, Yatsugatake, Hikosan, Hachimantai); evaluated separately and pooled. Landsat aggregated to the 500 m grid from forest cells; minimum 13 of 25 contributing fine cells. Common mask across candidates and published V1.1 500 m. Compare elevation-adjusted r and high-pass r at approximately 2.5 and 5 km; report matched regions, paired differences, geographic block bootstrap. Published V1.1 is a longer-period descriptive comparator, not the matched-duration control. The existing Landsat May–Oct multiyear climatology and the experimental June–Nov record differ seasonally/temporally; this is spatial cross-sensor validation, not a matched scene or ground-fog validation. Region set is pre-existing, not an entirely new geographic sample, but no Landsat target is used for fitting. Four original lockbox regions are a small supplementary check. Require positive local improvement relative to both the existing combined arm and baseline, with directionally consistent independent results, before considering further high-resolution product work. No change to V1.1.
