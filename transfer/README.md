# Spatial transfer of within-km S2 cloud contrasts
Follow-up after observing positive replication but negative raw transfer on run 51255768807. Same sampled cells, see docs/SPLIT.md. Each tile assigned to a 300 km EPSG:6933 grid block by mean sampled centre. Hold out a whole block, exclude training tile centres within 250 projected km of any test tile centre. For each contrast and fold, fit early-to-late slope sum(c)/sum(u) clipped to [0,1] on training tiles. Only early contrasts used at test sites. Gain is proportional MSE reduction against zero local contrast, not absolute cloud prediction. Intervals resample held-out block totals 5000 times with fixed fitted slopes. Descriptive, conditional on this temporal split. Monthly primary, pooled sensitivity.
Rows *_on20 compare the same 20 m target using separately calibrated orthogonal components up to the stated resolution. extra20_on20 is additional reduction relative to the original zero-contrast MSE. 250 m cells straddle native pixels, so 250 m is only evaluated on its own target. No attribution to physical clouds versus persistent SCL errors.


| mode    | scale          |   median_beta |    gain |      lo |      hi |   positive_blocks |   blocks |   positive_tiles |   tiles |
|:--------|:---------------|--------------:|--------:|--------:|--------:|------------------:|---------:|-----------------:|--------:|
| monthly | 100            |       0.32459 | 0.09811 | 0.0723  | 0.12282 |                22 |       22 |               89 |      95 |
| monthly | 100_within_500 |       0.26053 | 0.06442 | 0.04968 | 0.07856 |                22 |       22 |               87 |      95 |
| monthly | 20             |       0.30748 | 0.08771 | 0.06623 | 0.10822 |                22 |       22 |               86 |      95 |
| monthly | 20_within_100  |       0.23094 | 0.05118 | 0.03171 | 0.07146 |                17 |       22 |               75 |      95 |
| monthly | 250            |       0.35224 | 0.11555 | 0.08345 | 0.14649 |                22 |       22 |               87 |      95 |
| monthly | 250_within_500 |       0.27947 | 0.07376 | 0.05392 | 0.09202 |                22 |       22 |               89 |      95 |
| monthly | 500            |       0.4008  | 0.14854 | 0.10753 | 0.18829 |                22 |       22 |               87 |      95 |
| monthly | 500_on20       |     nan       | 0.05401 | 0.03745 | 0.07155 |                22 |       22 |               87 |      95 |
| monthly | 100_on20       |     nan       | 0.08208 | 0.05967 | 0.10428 |                22 |       22 |               88 |      95 |
| monthly | 20_on20        |     nan       | 0.09235 | 0.0691  | 0.11503 |                22 |       22 |               87 |      95 |
| monthly | extra20_on20   |     nan       | 0.01027 | 0.00618 | 0.01502 |                17 |       22 |               75 |      95 |
| pooled  | 100            |       0.33118 | 0.10106 | 0.07454 | 0.12789 |                22 |       22 |               89 |      95 |
| pooled  | 100_within_500 |       0.26539 | 0.06535 | 0.05002 | 0.08028 |                22 |       22 |               88 |      95 |
| pooled  | 20             |       0.31501 | 0.09081 | 0.06823 | 0.1134  |                22 |       22 |               86 |      95 |
| pooled  | 20_within_100  |       0.24055 | 0.05459 | 0.03409 | 0.07607 |                17 |       22 |               76 |      95 |
| pooled  | 250            |       0.35856 | 0.11917 | 0.08628 | 0.15294 |                22 |       22 |               88 |      95 |
| pooled  | 250_within_500 |       0.2839  | 0.07472 | 0.05481 | 0.09422 |                22 |       22 |               89 |      95 |
| pooled  | 500            |       0.40711 | 0.1541  | 0.11176 | 0.1971  |                22 |       22 |               88 |      95 |
| pooled  | 500_on20       |     nan       | 0.05613 | 0.03904 | 0.07525 |                22 |       22 |               88 |      95 |
| pooled  | 100_on20       |     nan       | 0.08458 | 0.06177 | 0.1086  |                22 |       22 |               88 |      95 |
| pooled  | 20_on20        |     nan       | 0.09552 | 0.07105 | 0.12053 |                22 |       22 |               87 |      95 |
| pooled  | extra20_on20   |     nan       | 0.01094 | 0.00664 | 0.01597 |                17 |       22 |               76 |      95 |
Source 81b48560c69f7a433b68741f1bc95ac07c30c55f run 51274635965
