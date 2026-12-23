# Cloud layers and Japanese mountain occurrence records
Exploratory presence-background test. No coordinates exported. GBIF Stewartia candidates from run 50450289907. Other GBIF JP records 1970–2025 with coordinates and no geospatial flags, year-stratified sample for large groups (up to 300 per year per bryophyte phylum and Dryopteris, multiple pages for Hymenophyllaceae), capped pages for tree controls, see sources.csv. Fern = Hymenophyllaceae, lichen = Usnea/Alectoria/Bryoria, bryo = available bryophyte phyla supplemented by Meteoriaceae and Lejeuneaceae. Not species richness or true absence. Dynamic API sample, publication needs archived GBIF download.
GLO90 >=200 m and relief >=200 m within 61x61 native pixels (clipped at degree edges). Approximate mountain regions defined by nearest named anchor within 70 km, pooling related anchors. Hold out all sites of a region, exclude training sites within 30 km of test locations. These are operational regions, not mapped range boundaries. Thin to approx 100 m bins per group. Random equal-area background in 20 km cells containing candidate records of any group, before mountain filters. Sensitivity at recorded tree, Dryopteris or other Parmeliaceae sites (Dryopteris for bryophytes). Drop background in occupied bins. Precision 0 includes unknown and <=1 km uncertainty; other rows require positive documented uncertainty at most indicated metres. Test minimum 3 cases and 5 background, training >=15 presences across >=2 regions containing both classes.
Frozen rows per comparison. WorldClim 2.1 2.5 arcmin BIO1/6/12/19, elevation and relief; add one annual mean EarthEnv cloud layer (12 months from figshare 10.6084/m9.figshare.1531955) or one annual Kiri S2 frequency from run 50450289907, 2018–2025. Require >=100 valid observations and >=90% area support. Nested UTM bins with fractional overlap at 250 m. Standardized linear and quadratic terms fitted in training only, L2 logistic regression C=0.1, equal training weight per region and class. Compare macro within-region AUC and class-balanced log loss. Positive loss_gain_pct is improvement. Delta is AUC minus base, vsEE is paired AUC difference vs EarthEnv, intervals from 5000 region resamples for >=4 regions. Descriptive, no correction for selecting a winner. Different products differ in sensor, period and scale. No inference of ground fog or precise microsite occupancy.


| taxon          |   records |   km |   m100 |   m20 |   regions |
|:---------------|----------:|-----:|-------:|------:|----------:|
| bryo           |      2058 |  332 |    143 |    59 |        35 |
| fern           |      3973 |   94 |     19 |     9 |        36 |
| fern_bg        |      3323 |  218 |    102 |    82 |        36 |
| lichen         |       119 |    9 |      0 |     0 |        14 |
| lichen_bg      |       595 |  122 |     69 |    41 |        26 |
| monadelpha     |       213 |   17 |      9 |     5 |        14 |
| pseudocamellia |       374 |   10 |      5 |     5 |        20 |
| random         |     38699 |    0 |      0 |     0 |        36 |
| serrata        |        93 |   11 |      3 |     2 |         7 |
| tree_bg        |      1824 |  154 |     64 |    34 |        30 |

| taxon          | background   |   precision | model   |   regions |   cases |   controls |     auc |    delta |       lo |       hi |     vsEE |   vsEElo |   vsEEhi |   wins |    loss |   loss_gain_pct |
|:---------------|:-------------|------------:|:--------|----------:|--------:|-----------:|--------:|---------:|---------:|---------:|---------:|---------:|---------:|-------:|--------:|----------------:|
| bryo           | random       |           0 | base    |        34 |    2057 |      37666 | 0.60546 |  0       |  0       |  0       | -0.00093 | -0.01449 |  0.01075 |      0 | 0.6829  |         0       |
| bryo           | random       |           0 | ee      |        34 |    2057 |      37666 | 0.60639 |  0.00093 | -0.01075 |  0.01449 |  0       |  0       |  0       |     19 | 0.68486 |        -0.28651 |
| bryo           | random       |           0 | k100    |        34 |    2057 |      37666 | 0.61765 |  0.01219 | -0.01231 |  0.04076 |  0.01126 | -0.00541 |  0.03015 |     19 | 0.68337 |        -0.06918 |
| bryo           | random       |           0 | k20     |        34 |    2057 |      37666 | 0.61815 |  0.01269 | -0.01148 |  0.0409  |  0.01176 | -0.00456 |  0.03037 |     19 | 0.68344 |        -0.07949 |
| bryo           | random       |           0 | k250    |        34 |    2057 |      37666 | 0.61603 |  0.01057 | -0.01277 |  0.03799 |  0.00964 | -0.00596 |  0.02746 |     18 | 0.68354 |        -0.09279 |
| bryo           | random       |           0 | k500    |        34 |    2057 |      37666 | 0.61538 |  0.00992 | -0.01323 |  0.03684 |  0.00899 | -0.00664 |  0.02627 |     19 | 0.68369 |        -0.11582 |
| fern           | random       |           0 | base    |        35 |    3971 |      37670 | 0.57897 |  0       |  0       |  0       |  0.00479 |  0.00175 |  0.00927 |      0 | 0.68828 |         0       |
| fern           | random       |           0 | ee      |        35 |    3971 |      37670 | 0.57418 | -0.00479 | -0.00927 | -0.00175 |  0       |  0       |  0       |      5 | 0.68964 |        -0.19695 |
| fern           | random       |           0 | k100    |        35 |    3971 |      37670 | 0.59269 |  0.01372 | -0.00884 |  0.04    |  0.01851 | -0.00443 |  0.04493 |     22 | 0.68701 |         0.18527 |
| fern           | random       |           0 | k20     |        35 |    3971 |      37670 | 0.59169 |  0.01272 | -0.00881 |  0.03755 |  0.0175  | -0.00422 |  0.0426  |     21 | 0.68723 |         0.15234 |
| fern           | random       |           0 | k250    |        35 |    3971 |      37670 | 0.59224 |  0.01327 | -0.00995 |  0.04038 |  0.01805 | -0.00526 |  0.04528 |     22 | 0.68712 |         0.16929 |
| fern           | random       |           0 | k500    |        35 |    3971 |      37670 | 0.5891  |  0.01013 | -0.01084 |  0.03418 |  0.01492 | -0.00624 |  0.03933 |     23 | 0.68751 |         0.11259 |
| lichen         | random       |           0 | base    |         8 |     110 |      12720 | 0.62911 |  0       |  0       |  0       |  0.01145 | -0.01054 |  0.03515 |      0 | 0.7863  |         0       |
| lichen         | random       |           0 | ee      |         8 |     110 |      12720 | 0.61766 | -0.01145 | -0.03515 |  0.01054 |  0       |  0       |  0       |      4 | 0.83606 |        -6.32854 |
| lichen         | random       |           0 | k100    |         8 |     110 |      12720 | 0.59389 | -0.03522 | -0.06936 | -0.00254 | -0.02377 | -0.05414 |  0.00979 |      2 | 0.85696 |        -8.98676 |
| lichen         | random       |           0 | k20     |         8 |     110 |      12720 | 0.59541 | -0.0337  | -0.06301 | -0.00564 | -0.02225 | -0.05013 |  0.00751 |      2 | 0.84759 |        -7.79517 |
| lichen         | random       |           0 | k250    |         8 |     110 |      12720 | 0.5958  | -0.03331 | -0.07163 |  0.00241 | -0.02186 | -0.05437 |  0.01298 |      2 | 0.86191 |        -9.61668 |
| lichen         | random       |           0 | k500    |         8 |     110 |      12720 | 0.59133 | -0.03777 | -0.072   | -0.0048  | -0.02632 | -0.05992 |  0.00734 |      2 | 0.86172 |        -9.59252 |
| monadelpha     | random       |           0 | base    |        10 |     208 |      13472 | 0.75854 |  0       |  0       |  0       |  0.03682 |  0.01337 |  0.06726 |      0 | 0.8316  |         0       |
| monadelpha     | random       |           0 | ee      |        10 |     208 |      13472 | 0.72172 | -0.03682 | -0.06726 | -0.01337 |  0       |  0       |  0       |      0 | 0.89059 |        -7.09334 |
| monadelpha     | random       |           0 | k100    |        10 |     208 |      13472 | 0.73044 | -0.02811 | -0.05991 | -0.00449 |  0.00872 | -0.01368 |  0.02964 |      3 | 0.88892 |        -6.89278 |
| monadelpha     | random       |           0 | k20     |        10 |     208 |      13472 | 0.73219 | -0.02635 | -0.05595 | -0.00461 |  0.01047 | -0.01129 |  0.03177 |      2 | 0.88151 |        -6.00182 |
| monadelpha     | random       |           0 | k250    |        10 |     208 |      13472 | 0.72957 | -0.02897 | -0.06143 | -0.00482 |  0.00785 | -0.0133  |  0.02671 |      3 | 0.89073 |        -7.1107  |
| monadelpha     | random       |           0 | k500    |        10 |     208 |      13472 | 0.7288  | -0.02974 | -0.06268 | -0.00514 |  0.00708 | -0.01528 |  0.02649 |      3 | 0.89367 |        -7.4642  |
| pseudocamellia | random       |           0 | base    |        16 |     370 |      23958 | 0.74212 |  0       |  0       |  0       |  0.0115  | -0.00552 |  0.03492 |      0 | 0.63072 |         0       |
| pseudocamellia | random       |           0 | ee      |        16 |     370 |      23958 | 0.73062 | -0.0115  | -0.03492 |  0.00552 |  0       |  0       |  0       |      8 | 0.63711 |        -1.01404 |
| pseudocamellia | random       |           0 | k100    |        16 |     370 |      23958 | 0.7351  | -0.00702 | -0.0225  |  0.00719 |  0.00448 | -0.02162 |  0.03177 |      6 | 0.64899 |        -2.89698 |
| pseudocamellia | random       |           0 | k20     |        16 |     370 |      23958 | 0.72994 | -0.01218 | -0.02783 |  0.0001  | -0.00068 | -0.02588 |  0.02546 |      4 | 0.6479  |        -2.72425 |
| pseudocamellia | random       |           0 | k250    |        16 |     370 |      23958 | 0.73698 | -0.00515 | -0.0226  |  0.01066 |  0.00635 | -0.021   |  0.03425 |      6 | 0.64835 |        -2.79512 |
| pseudocamellia | random       |           0 | k500    |        16 |     370 |      23958 | 0.73591 | -0.00621 | -0.02208 |  0.00817 |  0.00529 | -0.022   |  0.03349 |      6 | 0.64973 |        -3.01384 |
| serrata        | random       |           0 | base    |         5 |      90 |       6790 | 0.90217 |  0       |  0       |  0       |  0.00261 | -0.00708 |  0.01229 |      0 | 0.54709 |         0       |
| serrata        | random       |           0 | ee      |         5 |      90 |       6790 | 0.89957 | -0.00261 | -0.01229 |  0.00708 |  0       |  0       |  0       |      2 | 0.54515 |         0.35337 |
| serrata        | random       |           0 | k100    |         5 |      90 |       6790 | 0.89251 | -0.00966 | -0.02487 | -0.0005  | -0.00706 | -0.02567 |  0.01033 |      0 | 0.59064 |        -7.9613  |
| serrata        | random       |           0 | k20     |         5 |      90 |       6790 | 0.89247 | -0.00971 | -0.02538 | -0.00049 | -0.0071  | -0.02613 |  0.01035 |      0 | 0.59417 |        -8.60635 |
| serrata        | random       |           0 | k250    |         5 |      90 |       6790 | 0.89319 | -0.00899 | -0.02435 | -0.00019 | -0.00638 | -0.02523 |  0.01071 |      1 | 0.588   |        -7.47844 |
| serrata        | random       |           0 | k500    |         5 |      90 |       6790 | 0.89397 | -0.0082  | -0.02374 |  0.00045 | -0.00559 | -0.02458 |  0.01138 |      3 | 0.59138 |        -8.09624 |
Source 2bac1ad182b8bc7421fb90e85dbaade30eef493b run 51327097502
