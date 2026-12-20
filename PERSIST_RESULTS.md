# Three-hour persistence on held-out mountain stations

[Locked design](PERSIST_PLAN.md) · [MCI](https://github.com/zuizui0223/kiri/actions/runs/50560193351) · [Inputs](https://github.com/zuizui0223/kiri/actions/runs/50560330432) · [Evaluation](https://github.com/zuizui0223/kiri/actions/runs/50560585710) · [Replay](https://github.com/zuizui0223/kiri/actions/runs/50560692479)

**Decision** — The fixed persistence proxy did not improve both metrics over frozen MCI. Keep beta unchanged.

707 prior candidate IDs plus 10 km buffers were excluded in this saturation series. Other project studies may overlap. Of 624 candidates, 369 had paired ground and terrain inputs, 177 passed terrain and alignment filters and 171 formed 21 geographic windows with ≥3 stations. Observed ties left 20 day and 19 night rank estimates. All windows have equal weight. RMSE is computed after centering each series within its own window, in percentage points. Intervals resample paired windows 10,000 times. Differences are persistence minus comparator.

|Period and metric|MCI|SAT|Instantaneous|Persistence|Difference vs MCI (95% interval)|
|---|---:|---:|---:|---:|---:|
|Day RMSE|2.751|5.456|2.622|2.856|+0.105 (−0.533 to +0.798)|
|Day Spearman|0.282|0.467|0.445|0.426|+0.144 (−0.112 to +0.410)|
|Night RMSE|5.207|11.067|7.935|6.480|+1.273 (+0.191 to +2.389)|
|Night Spearman|0.263|−0.021|−0.128|−0.080|−0.343 (−0.582 to −0.132)|

Both metrics improved in 8/20 daytime and 2/19 nighttime windows with defined ranks. Relative to instantaneous support the three-hour rule improved night RMSE by 1.455 pp and rank by 0.049, but performance remained poor. Daytime pair concordance within 125 km increased from 85 to 104 of 149, nighttime decreased from 83 to 66 of 147. Pairs share stations.

Within 16 compact groups (58 stations), daytime RMSE rose from 2.83 to 3.23 and rank from 0.166 to 0.253. Night RMSE rose from 4.82 to 5.88 and rank fell from 0.069 to −0.076. Compact intervals resample groups which may share a broader window. Strict MCI vertical support left only 3 groups (19 stations).

For observed three-hour fog windows (15 regions, 131 stations), day RMSE changed from 2.149 to 2.085 and rank from 0.252 to 0.168. Night RMSE changed from 4.506 to 4.932 and rank from 0.143 to −0.183. The target counts consecutive hourly reports, with gaps and reported precipitation breaking sequences. This is not a direct measurement of continuous duration. ISD reporting varies. The proxy uses sampled days in 2016 and 2020, MCI uses 1991–2020, and ISD covers 2023–24. The proxy estimates spatial patterns without event matching or probability calibration.

[Summary](results/persist_summary.csv) · [Region scores](results/persist_regions.csv). Run `python persist_score.py` with numpy, pandas and scipy from this branch to reproduce the tables from archived station scores.

## Paired diagnostics

```text
CI compact day rmse 16 0.394545141051002 [-0.420187   1.3120222]
CI compact day rho 15 0.08698060404691195 [-0.2836634   0.44047379]
CI compact night rmse 16 1.056181668498604 [0.34033751 1.77628013]
CI compact night rho 14 -0.1451591118630718 [-0.57373707  0.29183673]
CI duration day rmse 15 -0.06333250446719631 [-0.68855672  0.69812481]
CI duration day rho 13 -0.08366910555738795 [-0.36420558  0.21983705]
CI duration night rmse 15 0.4260505746059645 [-0.64563215  1.40252465]
CI duration night rho 13 -0.3261996038689506 [-0.55200364 -0.09821652]
DELTA main day instant rmse 21 0.23417102978053705 [-0.08893645  0.58448342]
DELTA main day instant rho 20 -0.01835214886970722 [-0.05197581  0.01289053]
DELTA main day sat rmse 21 -2.599499560493225 [-4.39971221 -0.53139264]
DELTA main day sat rho 20 -0.04064533384705517 [-0.10794495  0.01867836]
BOTH main day ['ChinaN', 'GreatBasin', 'JapanN', 'JapanS', 'RockiesS', 'Sichuan', 'Sierra', 'Tibet']
CI main day rmse 21 0.10544144353272439 [-0.53342635  0.79763028]
CI main day rho 20 0.14404821979207086 [-0.11164481  0.40969255]
DELTA main night instant rmse 21 -1.4551622458110036 [-1.83143867 -1.07058501]
DELTA main night instant rho 19 0.048548848066318595 [0.0119734  0.09048234]
DELTA main night sat rmse 21 -4.586302225237409 [-5.93893263 -3.17380198]
DELTA main night sat rho 19 -0.05896655911360988 [-0.13283706  0.02947365]
BOTH main night ['JapanS', 'Sichuan']
CI main night rmse 21 1.2731065645137332 [0.190542   2.38895092]
CI main night rho 19 -0.34295357546977634 [-0.58244609 -0.13187208]
CI strict day rmse 3 -0.23278744990060662 [-0.93657948  0.7849884 ]
CI strict day rho 2 -0.1654761904761905 [-0.21428571 -0.11666667]
CI strict night rmse 3 -1.026006186874276 [-2.60931893  0.56491051]
CI strict night rho 2 -0.008333333333333331 [-0.01666667  0.        ]
```
