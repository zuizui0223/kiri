# External day and night MCI comparison

[Protocol](RANGE_PROTOCOL.md) committed before downloading external fog reports. The [Japanese regression](range_freeze.py) was frozen using 67,783 daytime and 44,858 nighttime rows, all in Japan in 2024. This tests a new additive terrain-only adaptation of the 5 km all-direction model, not the separate European 30 km model. Relative height, cumulative ascent and ridge excess are averaged across 72 bearings. Japanese weather is integrated out identically at every test station. The resulting offset is added to the corresponding frozen MCI index, without external fitting. Predictions are spatial scores, not calibrated fog probabilities.

[Global MCI lookup](https://github.com/zuizui0223/kiri/actions/runs/50558383014) uses the frozen climatology at station elevation. [Training](https://github.com/zuizui0223/kiri/actions/runs/50558362294) precedes the [first extraction](https://github.com/zuizui0223/kiri/actions/runs/50558484813). Two shards had missing land DEM tiles. [Recovery](https://github.com/zuizui0223/kiri/actions/runs/50558614881) excludes incomplete paths in shards 1 and 6. Shard 8 retains its successful original. Data sources are NOAA Global Hourly, Copernicus GLO-30 and ERA5. The station screen requires dry-report hours in both periods. Solar elevation above zero denotes day. Rectangle names refer to geographic panels and do not certify continuous mountain chains. Compact sensitivity uses complete linkage at 125 km, separately within each panel. The comparison uses a 1991–2020 cloud index against 2023–24 station fog, which also depends on reporting practice.


## Findings

Do not deploy. Of 193 sites with paired observations and terrain, 64 in 10 windows passed primary criteria. Day centered error changed by −0.018 pp (95% block interval −0.096 to +0.073) and rho by +0.100 (+0.034 to +0.170), remaining negative. Five regions improved on both measures. Night error changed −0.101 pp (−0.262 to +0.026), rho −0.004 (−0.011 to 0). No region improved both at night. Among pairs ≤125 km, concordance fell from 15 to 12 of 30 by day and 10 to 9 of 30 by night.

|Panel|Sites|Period|RMSE base → fixed (pp)|Rho base → fixed|
|---|---:|---|---:|---:|
|10 windows|64|Day|2.771 → 2.753|−.206 → −.105|
|10 windows|64|Night|6.256 → 6.156|−.325 → −.329|
|4 compact groups|12|Day|1.882 → 2.164|.092 → −.033|
|4 compact groups|12|Night|5.162 → 5.164|−.467 → −.467|

40 of 64 had essentially complete lowest-level fallback (share ≥0.99999), only one had no fallback. A strict regional analysis was impossible. At least one terrain variable was outside the Japanese range for 30 sites. Without clipping daytime RMSE increased to 2.795 pp. These are limitations on the baseline and on geographical transfer.

[Run](https://github.com/zuizui0223/kiri/actions/runs/50558753784) · [Primary results](results/range_main.csv) · [Site data A](results/range_points_0.csv) · [Site data B](results/range_points_1.csv) · [Score replay](https://github.com/zuizui0223/kiri/actions/runs/50558842557). Raw retrieval depends on upstream artifact retention. Replay uses the stored paired site tables.
