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


## RF38 and RF38C completed results (2026-12-31)

Both workflows succeeded. Same 251 regional grids, 753 elevation strata, 448 ERA5 times, 10,342 choices, 343 taxa. Average reconstructed fog frequency 12.4347% versus 12.4320% weighted stratum target (unweighted regional average shown), maximum per-stratum frequency discrepancy 0.5301 percentage points due to rounding. RF38C audited 196 tied hour bins; random tie-breaking changed 232 of 337,344 time-by-stratum slots, assigned zero-score slots 0 of 41,965 assigned fog slots. Mean reconstructed fog contact fraction 77.12% (cloud-contact rank is not observed fog).

| RF38C exposure metric, unweighted mean of 251 regions | Chronological | Matched shuffled |
|---|---:|---:|
| Potential wetness-weighted daylight | 0.35189 | 0.37287 |
| Fraction after >=24 h under dry-state threshold | 0.20779 | 0.15766 |
| Fraction after >=48 h under dry-state threshold | 0.08055 | 0.05384 |
| Elapsed dry-state time (h) | 12.379 | 9.691 |

These are modeled state metrics; not actual leaf dehydration or carbon. Clustering increases dry-state duration and reduces daylight wetting opportunity at equivalent fog amount and sampled rain coincidence.

| RF38C split / panel | Static RF37 | Weather-only | Shuffle | Chronology |
|---|---:|---:|---:|---:|
| Region, all | 1.14067 | 1.14432 | 1.14942 | 1.14601 |
| Region, filmy | 1.02775 | 1.03123 | 1.04421 | 1.03732 |
| Genus, all | 1.14250 | 1.14258 | 1.14278 | 1.14305 |
| Genus, filmy | 1.03246 | 1.04090 | 1.04559 | 1.04501 |
| Joint, all | 1.15366 | 1.15835 | 1.16397 | 1.16054 |
| Joint, filmy | 1.03720 | 1.04275 | 1.05600 | 1.04994 |

Lower NLL is better. Region all: chronology vs shuffle delta -0.00341 (group bootstrap interval -0.00591, -0.00080). Joint all: -0.00343 (-0.00603,-0.00069). Region filmy: -0.00689 (-0.01378,+0.00022). Joint filmy: -0.00607 (-0.01200,+0.00074). Genus-only increments not supported. The chronology-minus-shuffle increment arm did not improve on shuffle. Chronology beat shuffle for selected splits but **did not beat the simpler static RF37 model on any primary split**. Drying-rate sensitivities in RF38 (0.5 and 2) similarly failed to improve on static. No biological or meteorological basis for a national release correction; retain v1.2.

Main artifacts: [RF38](https://github.com/zuizui0223/kiri/actions/runs/52945875238/artifacts/18321917916), [RF38C](https://github.com/zuizui0223/kiri/actions/runs/52946546323/artifacts/18321298829).

## RF38B anatomy source completed

Publisher supplement acquired after alternate PMC retrieval failed. Hanba et al. DOI [10.1093/aob/mcad025](https://doi.org/10.1093/aob/mcad025), 66 rows in sample-description and 66 measured-anatomy rows joined by source ID. 45 exact-name matches to the Japanese trait compilation, 41 represented in the RF37 mountain-choice panel with 1,621 choices (including two filmy taxa). Four directly measured traits of interest: cell wall thickness, mesophyll thickness, porosity, chloroplast surface area facing intercellular air spaces. No direct desiccation tolerance claimed. [RF38B successful run](https://github.com/zuizui0223/kiri/actions/runs/52946633614). [RF38D model](https://github.com/zuizui0223/kiri/actions/runs/52947066126) tests whether these measured anatomy traits improve the same RF38C chronology-versus-shuffle comparison, controlling for published divergence-time proxy and original morphology. No synonym imputation.


## RF38D measured-anatomy test completed

After the first data-integrity check flagged a published porosity of 3.291 m3/m3 for Lemmaphyllum microphyllum, the record was excluded without guessing the intended value. The final matched panel has 40 taxa, 20 genera, 1,594 choice sets, two filmy taxa. All other source traits retained; invalid record separately exported. [Successful RF38D workflow 52947285236](https://github.com/zuizui0223/kiri/actions/runs/52947285236), artifact [18322905611](https://github.com/zuizui0223/kiri/actions/runs/52947285236/artifacts/18322905611).

| Split | Morphology weather | Morphology shuffle | Morphology chronology | Anatomy weather | Anatomy shuffle | Anatomy chronology |
|---|---:|---:|---:|---:|---:|---:|
| Region | 1.02607 | 1.02574 | 1.02879 | 1.07519 | 1.08846 | 1.08359 |
| Genus | 1.01872 | 1.02303 | 1.02425 | 1.03480 | 1.04326 | 1.03416 |
| Joint (all 25 held-out pairs) | 1.08190 | 1.08801 | 1.09175 | 1.13521 | 1.15214 | 1.14311 |

Anatomy chronology beat anatomy shuffle in genus holdout (-0.00910, bootstrap interval -0.01729,-0.00339) but not the morphology-weather comparator. In joint holdout, chronology improved over anatomy shuffle (-0.00903, -0.01747,+0.00244), not over morphology weather and rank was slightly worse. All measured-anatomy arms were inferior to their corresponding categorical morphology arms in NLL. This does not establish that anatomical traits are biologically irrelevant: the expanded interactions and small source panel are likely limitations, and direct drying-tolerance measurements remain sparse.

## Final decision

Keep published RealFog v1.2 unmodified and use RF37 static seasonal/diel layers for present ecological models. RF38C's chronological reconstruction increases proxy >=48h dry-state exposure in 231/251 regional grids (13 decreased, 7 exactly unchanged), and reduces modeled daylight wetting opportunity in all 251. These are model-derived physical signatures, not field validation. The added temporal complexity and unrestricted quantitative anatomy interactions did not provide robust additional biological predictive utility. Priority: independently measure leaf wetness/physiological dry-down and recovery, lengthen the weather sequence across complete years, and test a reduced pre-specified interaction model for measured anatomy x dry-spell burden, with high-resolution occurrence records where possible. No claim of true RL/trajectory IRL or improved meteorological frequency accuracy.
