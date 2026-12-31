# RF40A result — unchanged RealFog v1.2

Run [52974463536](https://github.com/zuizui0223/kiri/actions/runs/52974463536) succeeded. Same RF39 two full growing seasons, 251 grids, 753 altitude strata, 343 taxa/10,342 choice sets. Pre-existing model frozen as a logit offset, weather residual fitted second, fog-specific benefits residualized against static and weather predictors using training regions only. Actual/shuffled arms preserve all marginal frequencies and sampled rain coincidence.

## Joint held-out geographical block and genus (pooled seasons)
| Panel | Static | Weather | Shuffle trait | Actual trait |
|---|---:|---:|---:|---:|
| All morphology 343 | 1.153662 | 1.154999 | 1.156782 | 1.155715 |
| Filmy 15 (504 sets) | 1.037202 | 1.028673 | 1.030159 | 1.026840 |
| Anatomy 40 | 1.064846 | 1.071273 | 1.064286 | 1.064388 |
| LMA/N 89 | 0.947815 | 0.947975 | 0.947251 | 0.943468 |

Filmy actual trait minus static = -0.010361 (block bootstrap -0.019351,-0.002297); minus shuffle trait = -0.003319 (-0.006526,-0.000919). Prediction rank 0.763947 -> 0.766755. Actual minus weather is only -0.001833; paired CI against weather was not produced in RF40A and must be assessed, since most static-model gain comes from adding general weather. Separate-year predictors with same pooled coefficients: 2018 NLL 1.025662 (delta static -0.011540), 2019 1.030412 (-0.006790). Same static occurrence records, not independent biological temporal replication. Filmy is a prespecified subgroup, but only 15 taxa and previously used records; no direct leaf wetness measurement. LMA/N actual trait delta static -0.004347 (interval -0.014691,+0.007782), delta shuffle -0.003783 (-0.010295,+0.005336). All-morphology static is still superior, and measured-anatomy results uncertain.

## Follow-up
[RF40C run 52974906889](https://github.com/zuizui0223/kiri/actions/runs/52974906889) separately tests dry vs daylight vs upper-tail opportunity vs interactions; paired differences versus *weather* and matched shuffle, plus genus/taxon/region decomposition. Follow-up on same choices, not independent replication.
[RF40B run 52974214731](https://github.com/zuizui0223/kiri/actions/runs/52974214731) directly tests photographic dates on held-out mountain regions; in progress. Dated camera slopes are fraction-obscuration proxies, not direct point-visibility or observed leaf hydration. v1.2 artifact has not been modified.
