# V0.3: partial mountain contact and simultaneous upper cloud

Passive reflectance and thermal radiance do not identify fog beneath opaque upper cloud. A fog/no-fog binary classifier based on top-of-atmosphere spectral values cannot solve this nonidentifiability by higher pixel resolution. NOAA FLS uses lower-atmospheric model information in obscured scenes; aviation ceiling/visibility targets are not equivalent to surface FG. See https://vlab.noaa.gov/web/towr-s/goes-16-fog-and-low-stratus and https://doi.org/10.5194/nhess-21-1297-2021.

## Observation regime (distinct from fog state)
- satellite_supported: low cloud/surface spectral signal plausibly accessible, after phase/height/opacity checks. Even here cloud base is not directly observed.
- upper_cloud_obscured: low atmosphere unavailable to passive observation; use an independently calibrated meteorological/terrain expert, optionally temporal neighbors, but not upper-cloud reflectance as a direct surface observation.
- unknown: opacity, overlap or registration unresolved.
- no_data: acquisition failure/outage. Unknown and no-data remain NaN unless a separately validated estimator is developed for them.

Implement routing and exposure-by-source in kiri/obscuration.py. Classification of observation regime and actual calibration of its experts are still unimplemented; no numerical probabilities should be called calibrated before validation. Fit/validate on held-out mountain locations and weather episodes, with sufficient positive and negative labels in each regime. Use surface visibility and camera/ceilometer (local observations); profile cloud radar/lidar where available, recognizing attenuation and surface clutter. Report calibration, Brier score, prevalence, coverage by regime and uncertainty of clustered validation. Never infer obscured pixels are no fog. Do not fill unknown/obscured regimes with synthetic labels. Compare observed-only and all-weather model-assisted frequency; if a regime has no usable expert, show partial-identification bounds. These bounds do not include calibration uncertainty.

## Grazing vs full immersion
Given horizontally present liquid cloud and uncertain base/top, classify point as interior, contact within a margin of either interface, near but outside, or far outside. Edge distance is tunable (e.g. 20/50/100 m sensitivity), not a validated fog-water threshold. Estimate expected contact area and P(any/partial/all) via a shared layer displacement across DEM cells. A cloud covering only part of the horizontal footprint needs a separate horizontal cloud mask/latent coverage model; cannot assume vertical contact proves liquid-cloud presence. Distinguish contact, near-contact and visibility-defined fog. No deposition inference from proximity alone.

## Next real-data requirements
Acquire independent cloud phase/height/opacity support, vertical humidity/liquid-water/temperature profiles (GFS/ERA5 coarse priors; shallow valley fog may be unresolved), surface visibility and mountain observations. Estimate uncertainty in base/top, including horizontal mask and parallax. The current GSI/AHI co-registration audit is not a fog classification; the current functions have synthetic unit tests only. No real-data probability map is produced by this commit.
