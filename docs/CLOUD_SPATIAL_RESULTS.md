# Satellite cloud downscaling | Appalachian pilot

[Acquisition](https://github.com/zuizui0223/kiri/actions/runs/49836292869) · [Evaluation](https://github.com/zuizui0223/kiri/actions/runs/49837120356) · [Metrics](evidence/cloud_terrain.json)

Train on 320664 pixel-times in two southern boxes in 2023. Test two northern boxes on 12 dates in 2024. NOAA GOES-16 ABI-L2-ACMC good-quality BCM (cloudy or probably cloudy) nearest 18 UTC, native scan pixels projected to ground with no parallax correction. ERA5 0.25 degree total and low cloud, temperature and dew point depression, u/v wind. Linear and boosted models include elevation and four relief summaries. CNN adds a 17 by 17 relative terrain window sampled every 120 m from Copernicus GLO-90. No 90 m satellite labels.

| Test | Model | Pooled Brier | Within-cell AUC | Date interval 95% | Centered MSE |
|---|---|---:|---:|---|---:|
| 40–42 N, 79–77 W | ERA5 TCC | 0.173744 | 0.5000 | 0.5000 to 0.5000 | 0.157436 |
| 40–42 N, 79–77 W | Logistic | 0.156501 | 0.5082 | 0.4767 to 0.5345 | 0.157161 |
| 40–42 N, 79–77 W | Boosted trees | 0.172928 | 0.5105 | 0.4913 to 0.5273 | 0.157456 |
| 40–42 N, 79–77 W | CNN | 0.162496 | 0.5067 | 0.4871 to 0.5261 | 0.158094 |
| 43–45 N, 73–71 W | ERA5 TCC | 0.138684 | 0.5000 | 0.5000 to 0.5000 | 0.136933 |
| 43–45 N, 73–71 W | Logistic | 0.132219 | 0.5406 | 0.4833 to 0.5990 | 0.136287 |
| 43–45 N, 73–71 W | Boosted trees | 0.150100 | 0.5225 | 0.5053 to 0.5375 | 0.136764 |
| 43–45 N, 73–71 W | CNN | 0.157870 | 0.4855 | 0.4234 to 0.5369 | 0.137058 |

Mixed groups require at least two pixels per class at the same time and native ERA5 cell. 392 and 256 groups on 12 and 11 dates respectively. AUC weights groups equally within dates and then dates equally. Intervals use 3,000 date draws and do not cover regional or model uncertainty. Centered MSE averages groups equally after removing each group's prediction and observation means. Pooled Brier uses all test pixels. Logistic wins pooled Brier in both. CNN adds no consistent fine spatial skill and increases centered error versus uniform output. Test low-cloud labels with high cloud screened separately before considering MCI.