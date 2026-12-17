# Can terrain locate low liquid cloud at similar heights?

[Design](CLOUD_RANK.md) · [Run and per-pixel scores](https://github.com/zuizui0223/kiri/actions/runs/49946022220) · [Full comparisons](evidence/cloud_rank.json)

The earlier 40–42°N within-cell result (0.557) was matched by height alone (0.561). At the primary 50 m tolerance, the paired CNN scores 0.505 and 0.493. Neither paired gain over the archived binary CNN excludes zero. No consistent extra terrain support for deployment. At 10 m only, linear minus height has a positive interval in the first region, absent in the second. Treat as exploratory given multiple tolerances and very few dates.

Training used 240,925 candidate pairs in 714 cell-times. Pairwise loss sampled cell-times uniformly. Height is the 17 by 17 terrain patch mean, not point elevation. Within each cell-time the weather terms of the additive height model are constant. Shape retains relief, center deviation and directional slopes, which can remain correlated with elevation. Pairlinear and pairshape use penalized logistic loss on differences. Rank is a CNN trained with pairwise logistic loss. All rows give pair concordance, ties counted half, with equal cell-time weights within each date then equal date weights. The intervals use 5000 date resamples, conditional on training. Pairs share pixels. Narrower matching changes pair composition. Use no causal or 90 m cloud immersion interpretation.

| N | Max difference m | Groups | Pairs | Dates | Height | Linear | Shape | Tree | Binary CNN | Pair linear | Pair shape | Rank CNN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 40–42 | all | 294 | 263034 | 9 | 0.5608 | 0.5575 | 0.5381 | 0.5138 | 0.5260 | 0.5567 | 0.5034 | 0.5381 |
| 40–42 | 100 | 294 | 164522 | 9 | 0.5266 | 0.5286 | 0.5226 | 0.5150 | 0.5050 | 0.5230 | 0.5068 | 0.5125 |
| 40–42 | 50 | 294 | 98526 | 9 | 0.5192 | 0.5272 | 0.5241 | 0.5225 | 0.4991 | 0.5144 | 0.5100 | 0.5046 |
| 40–42 | 25 | 294 | 52762 | 9 | 0.5039 | 0.5296 | 0.5238 | 0.5298 | 0.4878 | 0.5093 | 0.5142 | 0.4986 |
| 40–42 | 10 | 289 | 21911 | 9 | 0.4871 | 0.5410 | 0.5240 | 0.5288 | 0.5017 | 0.5185 | 0.5178 | 0.4979 |
| 43–45 | all | 208 | 113224 | 11 | 0.5529 | 0.5271 | 0.5066 | 0.4837 | 0.4710 | 0.5465 | 0.4839 | 0.5440 |
| 43–45 | 100 | 208 | 56850 | 11 | 0.5066 | 0.4776 | 0.4721 | 0.4793 | 0.4609 | 0.5045 | 0.4962 | 0.5025 |
| 43–45 | 50 | 208 | 31724 | 11 | 0.4923 | 0.4717 | 0.4689 | 0.4763 | 0.4716 | 0.4964 | 0.4857 | 0.4927 |
| 43–45 | 25 | 206 | 16503 | 11 | 0.4988 | 0.4763 | 0.4721 | 0.4727 | 0.4674 | 0.4911 | 0.4877 | 0.4787 |
| 43–45 | 10 | 204 | 6806 | 11 | 0.5083 | 0.5048 | 0.5032 | 0.4936 | 0.4911 | 0.5329 | 0.5127 | 0.4695 |
