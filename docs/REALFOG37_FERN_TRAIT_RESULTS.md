# RF37 — Morphology-conditioned fern inverse habitat selection

## Scope and source

Published RealFog Japan v1.2 is immutable (archive SHA-256 `6bff476cf0d16eff5d2312497b961084c8ffe6738164bc3e07bd660fa804a5e9`). The work is an independent ecological-utility test, not a meteorological calibration or modification of the release. A one-step conditional maximum-entropy inverse-preference model is used; not trajectory IRL.

Source: Nitta et al., *Spatial phylogenetics of Japanese ferns: Patterns, processes, and implications for conservation*, Figshare [10.6084/m9.figshare.16655263.v2](https://doi.org/10.6084/m9.figshare.16655263.v2). The public matrix represents 300,685 specimens, 673 observed taxa in 1,377 20-km grids; 675 trait taxa, 668 exact matched complete trait taxa (40 filmy). The source artifact [52941809593](https://github.com/zuizui0223/kiri/actions/runs/52941809593) verified downloaded file MD5s. Overlap with earlier GBIF records is unknown.

## Primary comparison

251 eligible grids (at least 30% of land above 600 m and at least 50 specimens, then common complete data); 10,342 matched four-alternative choice sets, 343 taxa (504 sets/15 filmy taxa), 21 represented evaluation blocks. Terrain/seasonal climate, ordinary satellite cloud and collection effort plus their trait interactions form the baseline in every model. All fog arms add fixed v1.2 layers; models use equal species weights and ridge regularization. Background cells are not proven absences. Five-fold holdout by 100-km block, genus, or both; all alternatives lie in the same spatial block. Larger mountain coverage threshold is a sensitivity (168 grids, 6,027 choices/294 taxa).

| Evaluation | Subset | Baseline NLL | Annual fog NLL | Season + diel NLL | All timing by morphology NLL |
|---|---|---:|---:|---:|---:|
| Region, 30% | All | 1.1404 | 1.1399 | 1.1399 | 1.1407 |
| Region, 30% | Filmy | 1.0355 | 1.0351 | 1.0282 | 1.0277 |
| Genus, 30% | Filmy | 1.0343 | 1.0356 | 1.0327 | 1.0325 |
| Joint, 30% | All | 1.1908 | 1.1876 | 1.1871 | 1.1869 |
| Joint, 30% | Filmy | 1.0813 | 1.0819 | 1.0827 | 1.0813 |
| Region, 50% | Filmy | 1.1260 | 1.1268 | 1.1195 | 1.1161 |

Lower NLL is better. On the primary filmy regional split, all timing vs annual NLL delta = -0.0074 (block bootstrap interval -0.0182, +0.0048); at 50%: -0.0107 (-0.0261, +0.0061). Joint filmy split: -0.0006 (-0.0234, +0.0230), pairwise rank 0.7617 (annual) to 0.7387 (all morphology-timing), so no robust joint gain. The dry-only arm on joint filmy was 1.0763 vs 1.0819 annual, delta -0.0056 (-0.0207, +0.0091). Annual fog modestly improved joint all-taxa prediction; most incremental timing results were weak. These are ecological-choice NLL and ranking, not percentage point errors in fog.

**Decision:** continue investigating physiological response in filmy taxa separately; do not use these results to correct the product or claim a uniformly improved fern distribution model. The 20-km presence grid can contain lowland specimens and is not a direct 500-m validation. Traits are qualitative leaf morphology, not measured wetness or carbon. Climatological timing marginals do not measure event persistence.

## Measured trait source audit

RF37B source audit [52942537683](https://github.com/zuizui0223/kiri/actions/runs/52942537683) successfully downloaded and checked Nitta et al. 2021 (doi [10.1007/s10265-021-01318-z](https://doi.org/10.1007/s10265-021-01318-z), data [10.6084/m9.figshare.14184572](https://doi.org/10.6084/m9.figshare.14184572)). The physiology study is on Moorea, French Polynesia. Seven exact species labels match the Japanese trait table in both raw drying and light-response files: Callistopteris apiifolia, Crepidomanes bipunctatum, C. humile, C. kurzii, Didymoglossum tahitense, Hymenophyllum polyanthos, Vandenboschia maxima. This is label overlap before life-stage/treatment restrictions, not proof of cross-population trait equivalence. RF37C [52942783192](https://github.com/zuizui0223/kiri/actions/runs/52942783192) explicitly tests sporophyte-only physiological transfer and reports insufficiency rather than imputing unknown data.

Results: [RF37 workflow 52942363562](https://github.com/zuizui0223/kiri/actions/runs/52942363562). The artifact contains scores, coefficients and taxon-level aggregated scores only.

## RF37C measured physiology pilot — completed, not enough Japanese mountain comparisons

The source measurements were successfully processed, using sporophytes only, two days at magnesium nitrate (-86 MPa), 48 h after rewetting, with Fv/Fm recovery expressed relative to the pre-drying value; author-flagged light-curve outliers excluded. Observed maximum ETR is an empirical light-curve statistic, not net carbon fixation. All seven exact Japanese labels had at least three measurements for both metrics.

| Taxon | Mean Fv/Fm recovery ratio | Recovery n | Japanese 20-km recorded grids (all elevations) |
|---|---:|---:|---:|
| Callistopteris apiifolia | 0.279 | 8 | 4 |
| Crepidomanes bipunctatum | 0.975 | 11 | 3 |
| C. humile | 0.883 | 8 | 4 |
| C. kurzii | 0.749 | 8 | 4 |
| Didymoglossum tahitense | 1.048 | 8 | 15 |
| Hymenophyllum polyanthos | 0.919 | 16 | 266 |
| Vandenboschia maxima | 0.053 | 8 | 7 |

A ratio above 1 means measured post-treatment Fv/Fm exceeded the pre-treatment measurement; it is not a survival probability. In Japan, six of seven have only 3–15 occurrence grids at all elevations; the mountain-rich matched-choice panel fell below 100 usable choices. The software therefore made no comparative physiology-model performance claim. No imputation, transfer of unmeasured species physiology, or product modification. Next: obtain Japanese populations' measurements, broader fern physiological data (including outside Hymenophyllaceae), and paired high-resolution leaf-wetness time series. See [RF37C run 52942783192](https://github.com/zuizui0223/kiri/actions/runs/52942783192).
