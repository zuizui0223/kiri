# RF55–RF57: external transfer and probability-relative cap

Public RealFog Japan v1.2 is unchanged. RF55 acquired new-to-RF54 independent observation endpoints: historical Akagi (55 digitized monthly values in 2009–2016), Tanzawa Oyama (four 2019 seasonal means), and six NOAA 2025 highland stations (January–August; 48 monthly values), six with biological support (five NOAA and Oyama). The original five-region camera training cohort had 213 groups and 30,635 labels; the 40 km known-precision trait panel, 80 km train/test buffer, residualization, ridge, signed gate and inner strength selection were kept frozen as a recipe. Coefficients were fitted only to original eligible camera regions after buffering each target, not to external observations. Akagi and Unzen lacked direct fern-atlas support; retain v1.2 there. Fuji station was outside the 150 m pixel-height tolerance; not scored.

## Transfer results (site/region macro MAE, percentage points)

| Panel | Baseline | RF54 direction gate | RF57 relative cap |
|---|---:|---:|---:|
| Camera held region (5 regions; includes Northern Alps/Tateyama) | 7.43 | 4.00 | 3.99 |
| Camera held region and year (5 regions) | 7.91 | 5.19 | 5.18 |
| NOAA 2025 six stations | 3.07 | 3.14 | 2.55 |
| NOAA five biologically supported stations | 2.68 | 2.77 | 2.06 |
| Tanzawa Oyama | 11.72 | 11.34 | 11.34 |
| Akagi (fallback) | 16.59 | 16.59 | 16.59 |

Camera comparisons use period-matched original predictions, not the published monthly raster. The three external endpoint comparisons use actual released monthly normals (1991–2020); endpoint and period differences preclude pooling. NOAA visibility below 1 km is not uniquely fog. The historical point observations have been used elsewhere in Kiri; they are only new to RF54. NOAA 2025 was partial, and observations were screened by clock-hour coverage.

RF56 revealed saturation at zero in Karuizawa and Suwa, where the fixed absolute correction was excessive relative to baseline p. RF57 caps the already-computed correction to ±0.5 min(p,1−p) without altering the training set or estimated strength. It prevents zero truncation for nonzero baseline p. The result is exploratory and reuses RF56 observations; not a new blind test. At Karuizawa MAE remains 2.28 vs v1.2 2.03; Nikko improves 7.65→4.41. NOAA all-site RMSE (root of site macro MSE) 5.65→4.51. The cap preserves RF54 camera performance. No change to already corrected regions, no raster promotion or release.

## Reproduction

- [RF55 acquisition](https://github.com/zuizui0223/kiri/actions/runs/53140364079)
- [RF56 external transfer](https://github.com/zuizui0223/kiri/actions/runs/53140693371), verified against local results.
- [RF57 cap](https://github.com/zuizui0223/kiri/actions/runs/53140825501), local result table reproduced from RF54 and RF56 artifacts; check workflow artifact for CI status.

Next: freeze RF57 and obtain entirely unused high-elevation fog-specific observations, including a period-aligned visibility/weather-code endpoint, to distinguish seasonal mismatch from true spatial bias. An independent biological atlas remedy for Akagi/Unzen is needed; do not substitute neighboring grid values without validation.
