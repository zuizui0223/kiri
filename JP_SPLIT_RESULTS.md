# Japan daytime MCI rank transfer

[Plan](JP_SPLIT_PLAN.md) · [Inventory](https://github.com/zuizui0223/kiri/actions/runs/50587395020) · [Inputs](https://github.com/zuizui0223/kiri/actions/runs/50587511343) · [Initial scoring](https://github.com/zuizui0223/kiri/actions/runs/50587686819) · [Final replay](https://github.com/zuizui0223/kiri/actions/runs/50587943749)

**Insufficient independent high-mountain coverage.** The primary sample excludes earlier candidate IDs and 10 km buffers in this series. Of 159 new records in the Japanese inventory, 151 had a daytime MCI. Read failures and sparse ISD records limit coverage. Daytime visibility <1 km with a fog code, no recorded precipitation, ≥200 reports over ≥20 months, catalog and DEM checks and ≥300 m relief within 5 km were required. The final windows group stations geographically. Means preserved by permutation refer to these stations. Compact groups repeat the permutation locally.

|Sample|Windows / stations|Centered RMSE pp, MCI → permutation|Mean Spearman, MCI → permutation|
|---|---:|---:|---:|
|Latest station-specific three years|4 / 22|1.2514 → 1.2499|0.301 → −0.005|
|1991–93|5 / 25|1.1472 → 0.9820|0.189 → 0.504|
|2022–24 only|3 / 16|0.850 → 0.828|−0.024 → −0.215|
|Matched stations, 1991–93|4 / 21|1.258 → 1.223|0.104 → 0.284|
|Matched stations, latest|4 / 21|1.275 → 1.272|0.308 → 0.070|

Latest endpoints vary from 1997 to 2024. 20/22 latest and 23/25 early sites are below 100 m. Only Aso exceeds 500 m in each scored set. The two compact groups per period contain no sites above 100 m. One early window has constant observed frequencies. The 95% resampling intervals for rank changes span zero in both periods. Only four or five windows are available. Changes in reporting and time coverage preclude temporal attribution.

## Mechanism checks

Omitting frontal or Pacific proxy hours separately did not change primary aggregate scores at reported precision. No overlap was detected in the sampled primary daylight hours. Removing winter inflow hours raised early error to 1.132 and reduced early rho to 0.272. Hokkaido alone accounts for most of the early error contrast (3 sites). Latest rho falls to −0.134 on omission. The mean within-window association between coastal gradient and squared-error reduction is −0.164 early and −0.098 latest. Changes near numerical zero were rounded before ranking. Other metrics were unchanged by this precision fix.

These are fixed proxies on 576 sampled ERA5 hours in 2016 and 2020, restricted to daylight. Marine sectors use approximate polygons, two sea samples along a 25–250 km wind ray and 10 m winds. Coastal gradient uses the highest sampled GLO-30 point along 72 rays within 5 km, divided by nearest sea distance (floor 1 km). No event attribution or mountain summit generalization. Keep beta unchanged.

[Scores](results/jp_split_scores.csv) · [Summary](results/jp_split_summary.csv) · [Code](jp_split_score.py). Replay from the six archived station tables with numpy, scipy and pandas. Supplementary diagnostics follow.

```text
SENS modern latest 3 16.0 [ 0.84976073  0.82794748 -0.0243978  -0.21548172] [ 0. 15.]
SENS common early 4 21.0 [1.25802394 1.22267151 0.10432118 0.2840445 ] [ 1. 19.]
SENS common latest 4 21.0 [1.27519899 1.27168277 0.30821356 0.06988542] [ 1. 19.]
FLAG early Hokkaido [0.0138, 0.0, 0.1425, 0.0] 1996 1997
FLAG early Islands [0.0, 0.2148, 0.0, 0.0] 2024 2024
FLAG early Kyushu [0.0039, 0.0234, 0.0182, 0.0] 1997 2024
FLAG early North [0.0338, 0.0, 0.0931, 0.0] 1997 2024
FLAG early West [0.0069, 0.0185, 0.0213, 0.0] 2024 2024
SENS fresh early 5 25.0 [1.1471774  0.98203436 0.18901044 0.50361613] [ 1. 23.]
CI early 1 [-0.42408821 -0.01290544]
CI early 3 [-0.10584513  0.63798263]
FLAG latest Islands [0.0, 0.2148, 0.0, 0.0] 2024 2024
FLAG latest Kyushu [0.0035, 0.0208, 0.0177, 0.0] 1997 2024
FLAG latest North [0.0414, 0.0, 0.1009, 0.0] 1997 2024
FLAG latest West [0.0069, 0.0185, 0.0213, 0.0] 2024 2024
SENS fresh latest 4 22.0 [ 1.25143982  1.24992083  0.30064292 -0.0047129 ] [ 1. 20.]
CI latest 1 [-0.00670128  0.00210606]
CI latest 3 [-0.69487417  0.08416254]
SENS noHokkaido early 4 22.0 [1.24435655 1.20791618 0.08534726 0.33815483] [ 1. 20.]
SENS noHokkaido latest 4 22.0 [ 1.25143982  1.24992083  0.30064292 -0.0047129 ] [ 1. 20.]
SENS thinned early 5 23.0 [1.13354579 0.97013976 0.28234084 0.5020645 ] [ 1. 21.]
SENS thinned latest 4 19.0 [1.27280068 1.27352182 0.40233214 0.05489506] [ 1. 17.]
SENS compact early 2 6.0 [ 1.15338126  0.95131169 -1.          0.75      ] [0. 6.]
SENS compact latest 2 7.0 [ 1.02092666  1.01965771 -0.21081851 -0.31622777] [0. 7.]
```
