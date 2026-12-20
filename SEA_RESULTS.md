# Does maritime exposure explain daytime MCI reallocation gains?

[Plan](SEA_PLAN.md) · [ERA5](https://github.com/zuizui0223/kiri/actions/runs/50586993814) · [Analysis](https://github.com/zuizui0223/kiri/actions/runs/50587099632) · [Replay](https://github.com/zuizui0223/kiri/actions/runs/50587184454)

**No supported geographic rule for deployment.** Both metrics improved in 19/48 windows with rank variation, including 3/3 in Japan and 16/45 elsewhere. Two other Japanese windows lacked variation. This is exploratory reuse of 381 stations in 53 geographic windows across two earlier panels. The primary 32-window panel reproduced archived changes in centered RMSE and Spearman. Its upslope exposure coefficients were +0.102 and +0.111, respectively, with both intervals crossing zero.

Standardized rank regression slopes with panel adjustment, each predictor separately. Positive values indicate larger gains. Parentheses give 95% percentile intervals from 10,000 resamples of 10° centroid blocks (34 for RMSE, 31 for rank). 

|Predictor|RMSE gain|Spearman gain|
|---|---:|---:|
|Proximity to ocean|0.013 (−0.293, 0.331)|−0.038 (−0.361, 0.302)|
|Warm season onshore vapor flux|0.132 (−0.206, 0.421)|0.095 (−0.253, 0.396)|
|Humidity (negative VPD)|0.126 (−0.179, 0.398)|−0.010 (−0.318, 0.296)|
|Marine upslope frequency|0.175 (−0.149, 0.446)|0.159 (−0.173, 0.454)|

After dropping JapanWest alone the upslope estimates remained +0.155 and +0.137. Excluding all five Japan windows reduced them to +0.026 and +0.015. Neither the pooled joint models nor the multiplicity-adjusted single-predictor intervals distinguish a directional effect. Flux and upslope frequency are closely coupled (rank correlation 0.964), partly through their shared wind and ocean criteria.

Ocean distance uses a 0.025° connected water grid. ERA5 near-surface wind, temperature and dewpoint from 576 sampled hours in 2016 and 2020 describe directional moisture exposure. Upwind rise uses 30 m terrain profiles within 5 km. These proxies cannot trace water origin or establish a causal effect. ISD covers 2023–24 and MCI covers 1991–2020. No night or product changes.

[Station inputs](results/sea_sites.csv) · [Windows](results/sea_windows.csv) · [Coefficients](results/sea_effects.csv) · [Replay code](sea_score.py). Replay verified 64 rows from archived station features. The minus-West sensitivity was added after the pooled analysis.
