# S2 within-forest temporal replication
Same 2018–21 and 2022–25 monthly-balanced SCL observations as docs/S2_CONTROL.md. Fixed 100 m squares with all 100 WorldCover samples class 10. Within each panel keep identical forest area at every scale, requiring >=50 such squares per km square and >=7 in each 500 m quadrant. Clear additionally requires no observed snow in either period before assessing coverage. No inference to entire forest or to ground fog.
Forest-area weighted mean contrasts within km and nested contrasts (in). 250 m uses exact overlap with 20 m pixels; for common target scoring, the observed 20 m pixel is constant over its footprint. Fit nuisance and temporal coefficients in training blocks only per component using S2 control folds. Terrain terms as before; forest uses early snow controls; clear uses terrain alone. Replay is original no-snow subset before coverage filter. Groups count km squares except replay (100 m squares).
Summary gain relative to control-only residual MSE at each scale. Common compares reductions from adding early cloud information on the same fine target, divided by fixed control-only residual SS of orthogonal 500,100-in-500,20-in-100 bands. 250 and 100 are alternative subdivisions of 500; 100-250 compares their incremental reductions over their respective controls. Not a nested contrast. Intervals resample held-out block totals 5000 times with fitted models fixed. Exploratory, no multiplicity correction.


| panel   |    km |   squares |
|:--------|------:|----------:|
| clear   |  4569 |    380977 |
| forest  | 14256 |   1274870 |

| model           |   groups |         r |      r_lo |      r_hi |      gain |   gain_lo |   gain_hi |   gain_vs_raw |   positive_blocks |   blocks |
|:----------------|---------:|----------:|----------:|----------:|----------:|----------:|----------:|--------------:|------------------:|---------:|
| forest_500      |    14256 | 0.257274  | 0.198622  | 0.319943  | 0.0639469 | 0.0355551 | 0.0929823 |     0.0510985 |                20 |       22 |
| forest_250      |    14256 | 0.225176  | 0.172872  | 0.278704  | 0.0491281 | 0.0266793 | 0.0713594 |     0.041682  |                20 |       22 |
| forest_100      |    14256 | 0.200901  | 0.153631  | 0.247765  | 0.0392642 | 0.021095  | 0.0565973 |     0.0344457 |                20 |       22 |
| forest_20       |    14256 | 0.177319  | 0.13544   | 0.218062  | 0.0306675 | 0.0164976 | 0.0442081 |     0.0275204 |                20 |       22 |
| forest_250in500 |    14256 | 0.1696    | 0.125501  | 0.210436  | 0.0277919 | 0.0137389 | 0.040747  |     0.0255    |                21 |       22 |
| forest_100in500 |    14256 | 0.145214  | 0.106924  | 0.179908  | 0.0203383 | 0.0099312 | 0.0298048 |     0.0190788 |                22 |       22 |
| forest_20in100  |    14256 | 0.0616919 | 0.0427598 | 0.0811885 | 0.0033145 | 0.0012415 | 0.0051795 |     0.0032815 |                21 |       22 |
| clear_500       |     4569 | 0.239601  | 0.200943  | 0.292747  | 0.0535585 | 0.0301544 | 0.0825059 |     0.0432609 |                15 |       17 |
| clear_250       |     4569 | 0.201968  | 0.164576  | 0.253971  | 0.0379036 | 0.019369  | 0.061423  |     0.0325187 |                14 |       17 |
| clear_100       |     4569 | 0.175028  | 0.142116  | 0.222602  | 0.0282859 | 0.0140529 | 0.0469986 |     0.025113  |                15 |       17 |
| clear_20        |     4569 | 0.150878  | 0.122312  | 0.19352   | 0.02091   | 0.010191  | 0.0354163 |     0.0189516 |                15 |       17 |
| clear_250in500  |     4569 | 0.132804  | 0.0997482 | 0.179487  | 0.0160404 | 0.0056403 | 0.0295725 |     0.0149307 |                15 |       17 |
| clear_100in500  |     4569 | 0.105714  | 0.0808313 | 0.143662  | 0.0100286 | 0.0036367 | 0.0188618 |     0.0095544 |                15 |       17 |
| clear_20in100   |     4569 | 0.0248445 | 0.0217347 | 0.0326231 | 0.0005814 | 0.0003977 | 0.0010103 |     0.0005792 |                15 |       17 |
| replay          |   524327 | 0.0309177 | 0.0263783 | 0.0421627 | 0.0008975 | 0.0005908 | 0.0016267 |     0.000894  |                20 |       20 |

| panel   | scale   |      gain |        lo |        hi |   positive |   blocks |
|:--------|:--------|----------:|----------:|----------:|-----------:|---------:|
| forest  | 500     | 0.0235317 | 0.0126233 | 0.0356374 |         20 |       22 |
| forest  | 250     | 0.0306249 | 0.0161745 | 0.0457499 |         20 |       22 |
| forest  | 100     | 0.0327599 | 0.0173863 | 0.0484988 |         20 |       22 |
| forest  | 20      | 0.0333508 | 0.0177663 | 0.0491842 |         20 |       22 |
| forest  | 250-500 | 0.0070932 | 0.003533  | 0.0103171 |         21 |       22 |
| forest  | 100-250 | 0.002135  | 0.0008651 | 0.0034051 |         21 |       22 |
| forest  | 20-100  | 0.0005909 | 0.0002197 | 0.0009403 |         21 |       22 |
| clear   | 500     | 0.0207062 | 0.0113265 | 0.0333729 |         15 |       17 |
| clear   | 250     | 0.0247704 | 0.0128328 | 0.0405494 |         14 |       17 |
| clear   | 100     | 0.0251615 | 0.0130139 | 0.0414153 |         14 |       17 |
| clear   | 20      | 0.0252598 | 0.0130876 | 0.0415597 |         15 |       17 |
| clear   | 250-500 | 0.0040643 | 0.0014348 | 0.0074156 |         15 |       17 |
| clear   | 100-250 | 0.000391  | 0.0001673 | 0.0008235 |         13 |       17 |
| clear   | 20-100  | 9.83e-05  | 6.96e-05  | 0.0001634 |         15 |       17 |
Source b0c8f2203f5db0f08c4195cbf8a90dd2945d3ad5 run 51288188532
