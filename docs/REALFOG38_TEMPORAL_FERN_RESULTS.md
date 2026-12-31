# RF38 — Chronology-conditioned fog exposure, fixed RealFog v1.2

## Frozen experiment

Published v1.2 is not changed (SHA-256 6bff476cf0d16eff5d2312497b961084c8ffe6738164bc3e07bd660fa804a5e9). This is an ecological utility experiment, not new weather-label validation and not a release. RF37's same 251 20-km mountain-rich regions, 343 taxa and 10,342 four-option matched choice sets are retained. Three elevation strata per region (753), representative point nearest each stratum's geographic/elevation centre; fixed v1.2 hourly warm-season probabilities are averaged over all pixels within each stratum.

ERA5 pressure profiles and sampled preceding-hour precipitation and solar radiation are used at 3-hour steps during 14-day windows beginning 2018-06-08, 2018-09-08, 2019-06-08 and 2019-09-08 (448 times). An event sequence is reconstructed by ranking liquid-cloud fraction/proximity to the representative elevation and fixing the eight JST warm-season frequency marginals up to nearest-integer rounding (at most 0.5 timeslot per hour bin). This is not observed ground fog; it is a constructed sequence. The precipitation sample is not the preceding 3-hour total.

Compare actual ranked chronology against 32 shuffles in each window x JST hour x sampled rain status. The unitless wetness state is reset by reconstructed fog or sampled precipitation; it declines with pressure-profile VPD and shortwave flux. Daylight wetness and the fraction of sampled times after 24/48 hours without recovery are diagnostic proxies, not measured leaf hydration, survival, or net carbon. Drying-rate sensitivity 0.5/1/2; first 48 hours excluded to reduce initial-condition effects. RF38C additionally randomizes tied cloud scores, partitions shuffle by warm-up/evaluation interval, and audits zero-score assignments.

Baseline includes RF37 terrain/climate, survey effort, static annual/seasonal/diel fog including non-rain fog, with morphological interactions. Weather-only adds sampled rainfall, VPD, temperature, radiation and rain-only state. Equal-dimensional chronology and shuffle arms plus an incremental chronology-minus-shuffle arm. Held-out geographic block, genus, and exhaustive 25 paired joint folds (each test point predicted once; no test block or genus in training). Ridge fixed, species-weighted NLL and rank. No actual organism decisions or action trajectories; a dynamic exposure proxy followed by conditional inverse habitat-choice model, not full RL or trajectory IRL.

## RF38P existing RF35 sequence diagnostic — completed

Using the previously retrieved RF35 point_timeseries.csv.gz, warm-season samples (Akagi 11,272, Tanzawa Oyama 1,472) were ranked by period-specific RF35 model probability within site/year/month/JST hour. Integer event counts exactly preserved under 256 permutations in each year/month/hour bin. This diagnostic is fog-only (rain and plant hydration not available) and *does not* use v1.2 frequency as the exact target, unlike RF38 national run.

| Site | Fog frequency both | >=48h since reconstructed fog, chronological | shuffled | >=9h in reconstructed fog, chronological | shuffled |
|---|---:|---:|---:|---:|---:|
| Akagi | 29.35% | 26.17% | 1.16% | 19.15% | 3.21% |
| Tanzawa Oyama | 42.26% | 14.15% | 0.19% | 30.29% | 9.26% |

The model-generated fog sequence clusters in time; matching total frequency is not enough to match prolonged fog-free periods or fog persistence. This is not empirical validation of a specific fog sequence or dehydration. Precipitation may interrupt actual plant drying. Reproducible script: scripts/rf38_point_chronology_diagnostic.py.

## Workflows

- RF38: https://github.com/zuizui0223/kiri/actions/runs/52945875238
- RF38C: https://github.com/zuizui0223/kiri/actions/runs/52946546323
- RF38B anatomy: Hanba et al. (2023), DOI 10.1093/aob/mcad025, 66 naturally collected fern taxa; direct leaf anatomy (not desiccation resistance). Source acquisition attempted independently. RF37C physiological data remain limited to seven exact-name taxa measured on Moorea, with insufficient mountain choice support for reliable physiology-specific transfer.
