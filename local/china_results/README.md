# East China frozen comparison

[Selection](https://github.com/zuizui0223/kiri/actions/runs/51488610514) · [Weather and terrain](https://github.com/zuizui0223/kiri/actions/runs/51488749981) · [Paired test](https://github.com/zuizui0223/kiri/actions/runs/51490041425), artifact 17729036237. Scripts and inputs are named in the china workflows. See ../china_protocol.md. Scoring reproduced independently from matched.csv.gz. Archived score tables remain usable after workflow artifact expiry.

46 Chinese stations from NOAA Global Hourly, 27–36 N and 114–122 E, outside Japan training and Korean audit. Same archive family, independent sites. Four coordinate quadrants split at 31.5 N and 118 E (7–17 sites). At 00/06 UTC ±30 min, valid visibility <1 km with MW 41–49 or AW 30–35 counts as fog. One low visibility report without known weather omitted. 2021 524/33174 and 2024 486/30565. This is a two-time daily test. Annual contrast reconciliation uses predicted station means over observed hours (scheduled sensitivity uses all target hours). No site labels used for coefficient estimation. No real-time or 90 m raster skill claim.

|Year|Model|Pooled AP|Mean regional Spearman|Station MAE pp|
|---|---|---:|---:|---:|
|2021|Horizontal|.1714|.087|1.831|
|2021|Lee|.1549|.075|1.866|
|2021|Contrast|.0782|.078|1.303|
|2024|Horizontal|.1902|.138|1.711|
|2024|Lee|.1673|.154|1.742|
|2024|Contrast|.0960|.321|1.187|

Contrast loses detection against both and reduces absolute frequency error in both years. Paired stratified station bootstrap intervals exclude zero for these comparisons. Rank gains unresolved. MAE gains over recalibrated raw also unresolved. Keep horizontal as detection reference. No adoption. Fixed-fit intervals condition on years and regions. Different model families prevent causal attribution.

Post hoc diagnostics: AP loss persists across all single-station deletions and after excluding Huang Shan and Lu Shan together (434 of 1010 fog reports, station heights exceed DEM by 436 and 290 m). Mean within-site AP at event sites favors horizontal over contrast (.297 vs .132 and .289 vs .151). No station selection based on model performance.
