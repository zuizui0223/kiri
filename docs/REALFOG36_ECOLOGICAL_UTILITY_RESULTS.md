# RF36 — ecological utility of fixed RealFog v1.2 (2026-12-31 JST)

[Run 52928530312](https://github.com/zuizui0223/kiri/actions/runs/52928530312) completed successfully; artifact `rf36-ecological-utility-results` (18314796139). No released grid or fog calibration changed.

## Scope
Reused GBIF occurrence records and CHELSA + terrain + slope-cloud controls from runs 51756742815 and 51495987165. Restricted to valid 600 m+ release cells, common support across predictors, and one target/control record per 500 m cell. Compared fixed v1.1 and v1.2 with 100 km held-out spatial groups. High-quality fog-taxa includes <=1 km stated uncertainty OR agreement of reported elevation within 100 m of DEM (with no stated uncertainty >1 km); the latter does not establish horizontal accuracy. The two sampling panels can overlap. No exact coordinates published.

| Panel | Target/control cells | Target species | AUC climate+terrain | + annual v1.2 | + warm/cold & warm night–day | + non-rain fog |
|---|---:|---:|---:|---:|---:|---:|
| Precise ferns <=1 km | 34/646 | 13 | .7174 | .7203 | .7300 | .7176 |
| Precise ferns <=500 m | 13/435 | 7 | .7411 | .7450 | .7279 | .7362 |
| Broad fern quality subset | 133/252 | 14 | .6838 | .6819 | .6839 | .6794 |
| Broad fern records | 1839/2404 | 25 | .6245 | .6242 | .6223 | .6223 |
| Usnea vs other Parmeliaceae, quality | 31/228 | 11 | .7712 | .7757 | .7519 | .7815 |
| Usnea vs other Parmeliaceae, all | 78/555 | 14 | .7614 | .7662 | .7744 | .7733 |
| Liverwort vs moss (exploratory) | 166/320 | 106 | .5244 | .5216 | .5384 | .5205 |

Balanced log loss for <=1 km filmy fern group: .6788 → .6521 for seasonal + diurnal predictors (change −.0267, paired 100 km block bootstrap interval −.0604 to −.0017), but only 34 positive cells and the stricter <=500 m panel does not reproduce the diurnal gain. In the larger quality fern subset, the diurnal change is +.0037 (−.0028 to +.0117); broad panel essentially zero. Usnea non-rain fog improves balanced log loss in quality (.5817 → .5702; change −.0115, interval −.0255 to −.0034) and all (.5854 → .5601; −.0253, interval −.0360 to −.0106), but **standardized fog coefficients are negative across folds**, so this is not evidence of positive fog dependence and may reflect ecology, observation biases or habitat confounding. No lichen target occurred in v1.2-corrected cells on these supports. Only 7 and 9 target cells in the two quality fern panels were corrected (p2 <=1 km / broad quality), limiting the v1.1/v1.2 contrast.

## One-step inverse preference (conditional maximum entropy, NOT trajectory IRL)
For each target cell, compare up to four observed reference-group cells in the same 50 km block and 100 m elevation band. Fit softmax reward with fixed L2 penalty on training blocks only. Secondary matching also requires the same GBIF dataset. Controls are not verified absences. Positive evidence requires predictive improvement, not just a fitted reward coefficient.

- 42 matched quality fern choice sets (11 evaluation blocks) without dataset matching: climate+terrain NLL .6580; add seasonal/diel fog .6838 (worse).
- 21 matched quality fern choice sets (8 blocks) with dataset matching: .9405 → .8826 (−.0579, interval −.1507 to −.0037), but pairwise rank unchanged .5238; small exploratory result.
- 949 broad source-matched fern choices: 1.1878 → 1.1874 (−.0004, −.0022 to +.0013); no transferable gain.
- 20 p2 source-matched fern choices: +.0318 NLL (worse). Source-matched lichen quality: only 3 scored choices / 1 block, not interpretable.

## Interpretation
Seasonal and diel fog are worth pursuing for filmy ferns, and non-rain fog for lichens, but neither is a robust positive ecological validation of v1.2 across panels. Distinguish prediction of taxonomic group from species occupancy, and from independently observed meteorological fog. Stratify by species/epiphytic habit and measured desiccation tolerance; expand high-accuracy occurrence records before more flexible models. Treat vegetation as external ecological evidence, not fog labels. The selected contrasts are exploratory (multiple arms, overlapping panels, no multiplicity adjustment). True IRL would need a defined dynamical process and observed transitions/trajectories; static occurrence records permit only inverse preference/maximum entropy estimation.
