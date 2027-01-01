# RF58–RF59: bryophyte coverage and transfer audit

## Acquisition

RF58 ([run 53141394027](https://github.com/zuizui0223/kiri/actions/runs/53141394027)) acquired the original BET data (van Zuijlen et al. 2023, DOI [10.16904/envidat.348](https://doi.org/10.16904/envidat.348)) and queried Japanese GBIF records for Bryophyta, Marchantiophyta and Anthocerotophyta around 18 exact original-grid centres. In the queried bounding boxes, 9,018 unique geospatially valid dated records covered 1,042 species; only records with known coordinate uncertainty <=20 km and uncertainty disk wholly within 40 km of each centre were used for composition. The raw occurrence coordinates are not distributed. BET attributes were extracted from the original file, using `friendly_name`, `indF`, and `epiphyte`; 1,142 complete unambiguous binomials in the source, of which 260 source taxa matched occurrence records across neighbourhoods. Accepted species exact match first, unambiguous exact reported binomial fallback (24 aliases). One species contributes once per cell. The European ecological indicators are proxies, not direct measurements of fog or universal physiological traits.

17/18 grid cells have >=5 trait-matched species and >=10% trait match fraction. This includes all nine Kiri camera regions (333 groups, 48,803 labels), seven of eight external sites, and one previously unsupported external site (Unzen, 9 of 32 matched species). Akagi is still unsupported (3 of 6). No coordinate substitution was made.

## Transfer results

RF59 ([run 53141784159](https://github.com/zuizui0223/kiri/actions/runs/53141784159)) estimated bounded offsets from camera residuals only, residualizing species-level mean moisture indicator, epiphytic fraction, and liverwort fraction on location, elevation and effort. Each held mountain region was removed with an 80 km geographic buffer; correction strength selected only by inner held-region error; no external fog observations were used to estimate offsets. The original RF57 branch was held unchanged; the primary extension adds the new correction only where no RF57 support exists. An equal-weight hybrid was an exploratory comparison. Camera means weight each region equally.

| Panel (MAE, percentage points) | v1.2 | RF57 with fallback | RF59 coverage extension | RF59 hybrid50 |
|---|---:|---:|---:|---:|
| All nine camera regions | 4.94 | 3.03 | 3.18 | 4.07 |
| Four regions without RF57 trait support | 1.82 | 1.82 | 2.16 | 2.16 |
| Five RF57 covered camera regions | 7.43 | 3.99 | 3.99 | 5.59 |
| Six 2025 NOAA visibility stations | 3.07 | 2.55 | 2.55 | 2.53 |
| Akagi historical monthly | 16.59 | 16.59 | 16.59 | 16.59 |
| Tanzawa Oyama seasonal | 11.72 | 11.34 | 11.34 | 11.53 |

Trait-only ablation, all nine camera regions: baseline 4.94, moisture 5.05, epiphyte 4.98, liverwort fraction 4.94, joint 5.21. The joint correction did not transfer better than RF57. Unzen acquired adequate bryophyte data, but nested strength selected zero; no change to the v1.2 prediction. Akagi remains unsupported. This is a useful coverage expansion, not evidence to deploy a bryophyte correction.

GitHub and local camera scores agree (numeric tolerance 1e-8). External main scores agree; a minor numeric discrepancy in the epiphyte-only NOAA ablation (0.001 percentage point) does not change the decision. RF59 is not an independent prospective test since it reuses previously evaluated cohorts. The published v1.2 product remains unchanged; do not promote RF59.

## Next frozen check

RF60 tests the existing RF57 against NOAA records from the release-normal period (1991–2020), and 2026 if accessible, and distinguishes low visibility, near-saturated low visibility, and explicit reported fog with low visibility. Source: NOAA ISD format documentation (manual weather codes 41–49, automatic 30–35; exclude previous-hour and distant-fog codes). Predictions are fixed before the new observations are read. 2026 is a new year of the same sites, not new locations. Run: [53142039409](https://github.com/zuizui0223/kiri/actions/runs/53142039409).
