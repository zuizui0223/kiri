# Historical summit data recovery in Japan

[Plan](JMA_PEAK_PLAN.md) · [Archive acquisition](https://github.com/zuizui0223/kiri/actions/runs/50588218896) · [Station history](https://github.com/zuizui0223/kiri/actions/runs/50588364080) · [MCI](https://github.com/zuizui0223/kiri/actions/runs/50588424318) · [ERA5](https://github.com/zuizui0223/kiri/actions/runs/50588443410) · [Model extraction](https://github.com/zuizui0223/kiri/actions/runs/50588523339) · [Scoring](https://github.com/zuizui0223/kiri/actions/runs/50588589308) · [Replay](https://github.com/zuizui0223/kiri/actions/runs/50588682239)

NOAA global hourly files for 1983–85 provided visibility and present weather. Build each URL as https://noaa-global-hourly-pds.s3.amazonaws.com/1983/47751099999.csv using year and station key. The attempted Tsukuba key 47627099999 returned HTTP 404 for all three years. No humidity substitution. JMA hourly pages sampled on each 15th at 09 and 15 JST yielded no populated weather/visibility pairs across four stations including Unzen. Annual fog days came from JMA annually_s (view a4) independently of the hourly calculation. These are different summaries of potentially shared observations. Unzen is excluded from the three-site ranking.

Station coordinates follow [JMA station history](https://www.data.jma.go.jp/stats/mdrr/man/kansoku_gaiyou.html), smaster.index records 751, 894 and 821 valid during 1983–85. MCI and SAT are re-extracted at the same coordinates and reported heights. Frozen climatologies cover 1991–2020 (MCI) and sampled 2016/2020 daytime hours (SAT). ISD filters use solar elevation above zero, accepted visibility, valid temperature/dewpoint, no reported precipitation, and visibility <1 km plus fog code. Reports are mostly 09 and 15 JST. Earlier archived data already included Aso in another period.

|Site|Height m|GLO-30 m|JMA annual fog days, mean|Day events / reports|Matched events / 1149|MCI %|Reallocated %|
|---|---:|---:|---:|---:|---:|---:|---:|
|Ibuki|1376.8|1261.4|310|522 / 1639|292|12.256|13.339|
|Tsurugi|1945.6|1889.5|274.7|288 / 1562|149|13.339|12.484|
|Aso|1143.7|1140.5|212.3|160 / 1590|58|12.484|12.256|

On common timestamps centered RMSE fell from 8.544 to 7.926 pp. Over station-specific valid hours it fell from 9.136 to 8.516 pp. Spearman rose from −0.5 to 1 in both panels and each year. Permutation preserves the mean and cannot fix the narrow spread. The 100 m elevation rule excludes Ibuki. Tsurugi and Aso already have the correct ordering, so reranking those two changes nothing. These distant stations cannot support within-range inference. No product change.

[Counts](results/peak_counts.csv) · [Annual archive](results/peak_annual.csv) · [Model values](results/peak_models.csv) · [Scores](results/peak_scores.csv). Run summit_score.py with numpy, pandas and scipy to replay from archived aggregates. Fixed is the earlier daytime label definition. Fixed_paired intersects observation timestamps. Month resampling tests temporal variability only. Sparse single-hour diagnostics are not used for inference.

Replay verified 36 score rows. Resampling the 36 observed months 10,000 times gave a conditional RMSE difference interval of −0.696 to −0.512 pp for station-specific valid hours. This does not capture station selection uncertainty.
