# RF39 — reduced wetness/leaf-trait test

Published RealFog Japan v1.2 is unchanged. This experiment asks whether additional information about when wetness occurs helps explain fern regional incidence, not whether plant records provide independent fog-frequency labels.

## Frozen comparisons
- RF38C source: run 52946546323; same RF37 choice sets, 251 mountain-rich 20-km grids, 753 representative altitude strata, 10,342 case/control sets and 343 represented taxa. RF38D source: measured Japanese fern anatomy, 40 taxa in these choice sets.
- Fixed ridge penalty and region/genus GroupKFold; joint held-out region and genus crosses both folds. All comparisons use the same choices within panel. Static covariates and their morphological interactions are maintained; six shared weather/rain-only state covariates, then only two shared temporal metrics and two prespecified interactions.
- Dry48 × filmy / cell wall thickness; wetlight × filmy / chloroplast surface. Filmy and anatomy are **proxies**, not direct drought tolerance or assimilation. Anatomy panel includes divergence age × static environment in all arms.
- Compare static, weather, shared chronological/shuffled predictors, both interactions with chronological/shuffled predictors, and each single chronological interaction. Primary outcome joint held-out species-balanced choice NLL; smaller is better. Report rank and paired block bootstrap, not causal inference. Neither model is trajectory RL or trajectory IRL.
- RF39A: [run 52950230109](https://github.com/zuizui0223/kiri/actions/runs/52950230109).

## Long season test
- RF39B: [run 52950381426](https://github.com/zuizui0223/kiri/actions/runs/52950381426).
- 2018 and 2019, May–October; 368 days × eight 3-hour samples = 2944 slots. Reuse verified exact 448 RF38 timestamps, acquire 2496 new. Preserve released hourly-frequency marginals per year; 32 shuffles preserving monthly/hourly/rain/warm-up classes. The first 48 hours of each year excluded from state summaries. All sampled rain and solar inputs describe previous-hour conditions, not complete 3-hour totals. Separate year predictions are sensitivity checks on static fern records, not independent annual biological observations.
- Vectorized state self-test matches RF38's original scalar calculation.
- Apply exact same model specification to pooled and individual seasons; no tuning on results.

## Additional source audit
- RF39C: [run 52950574888](https://github.com/zuizui0223/kiri/actions/runs/52950574888).
- 345-species fern functional trait archive: [Zenodo 3987671](https://zenodo.org/records/3987671).
- 30-species direct photosynthetic / anatomical study: [Zhang et al., 2014](https://doi.org/10.1371/journal.pone.0084682).
- 19-species gas exchange archive: [Mendeley](https://data.mendeley.com/datasets/zkffg6486k/1).
- Exact binomial matches only; source coverage is not a count of valid physiological measurements. Different measurement protocols cannot be pooled blindly. All results must be reviewed prior to model inclusion.
