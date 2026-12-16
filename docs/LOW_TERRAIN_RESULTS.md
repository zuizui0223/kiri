# Appalachian satellite downscaling | Low liquid tops

[Acquisition](https://github.com/zuizui0223/kiri/actions/runs/49935511665) · [Evaluation](https://github.com/zuizui0223/kiri/actions/runs/49935946679) · [Metrics](evidence/low_terrain.json)

Same 36 GOES-16 scans as the all-cloud pilot. Good mask clear pixels versus good mask cloudy pixels with good ACTPC liquid or supercooled phase and nearby good ACHAC height 0–3000 m above sea level. Higher or ambiguous cloudy pixels excluded. Standard ~10 km top retrieval serves as a coarse screen on nominal 2 km phase and mask pixels. Largest center separation 8.31 km. All products used CONUS scans. No parallax adjustment. 180,979 southern training pixel times (36,814 positive), 23 usable dates after 2023-06-19 lost all pixels. All 12 northern evaluation dates retained at least one pixel across the two boxes. AUC uses only dates containing mixed cells with at least two examples per class. Equal weight to groups within day then days. 3000 date bootstrap draws, no geographic uncertainty.

| North box | Screen | Mixed | Days | Model | Within-cell AUC | Date interval | Brier | Centered MSE |
|---|---|---:|---:|---|---:|---|---:|---:|
| 40–42 N | main | 294 | 9 | ERA5 total | 0.5000 | 0.5000 to 0.5000 | 0.219506 | 0.155417 |
| 40–42 N | main | 294 | 9 | Prior all-cloud CNN | 0.5369 | 0.5130 to 0.5652 | 0.211882 | 0.155717 |
| 40–42 N | main | 294 | 9 | Logistic | 0.5575 | 0.5270 to 0.5908 | 0.164280 | 0.155049 |
| 40–42 N | main | 294 | 9 | Tree | 0.5138 | 0.4900 to 0.5459 | 0.180189 | 0.155686 |
| 40–42 N | main | 294 | 9 | Low CNN | 0.5260 | 0.4804 to 0.5807 | 0.158401 | 0.156400 |
| 40–42 N | 2000 m | 286 | 9 | ERA5 total | 0.5000 | 0.5000 to 0.5000 | — | — |
| 40–42 N | 2000 m | 286 | 9 | Prior all-cloud CNN | 0.5411 | 0.5128 to 0.5778 | — | — |
| 40–42 N | 2000 m | 286 | 9 | Logistic | 0.5589 | 0.5251 to 0.5964 | — | — |
| 40–42 N | 2000 m | 286 | 9 | Tree | 0.5210 | 0.4990 to 0.5554 | — | — |
| 40–42 N | 2000 m | 286 | 9 | Low CNN | 0.5290 | 0.4808 to 0.5906 | — | — |
| 40–42 N | shared | 294 | 9 | ERA5 total | 0.5000 | 0.5000 to 0.5000 | — | — |
| 40–42 N | shared | 294 | 9 | Prior all-cloud CNN | 0.5314 | 0.5126 to 0.5510 | — | — |
| 40–42 N | shared | 294 | 9 | Logistic | 0.5506 | 0.5234 to 0.5797 | — | — |
| 40–42 N | shared | 294 | 9 | Tree | 0.5037 | 0.4846 to 0.5259 | — | — |
| 40–42 N | shared | 294 | 9 | Low CNN | 0.5204 | 0.4765 to 0.5720 | — | — |
| 43–45 N | main | 208 | 11 | ERA5 total | 0.5000 | 0.5000 to 0.5000 | 0.134369 | 0.149224 |
| 43–45 N | main | 208 | 11 | Prior all-cloud CNN | 0.4864 | 0.4176 to 0.5426 | 0.190058 | 0.149099 |
| 43–45 N | main | 208 | 11 | Logistic | 0.5271 | 0.4679 to 0.5880 | 0.138197 | 0.148291 |
| 43–45 N | main | 208 | 11 | Tree | 0.4837 | 0.4560 to 0.5117 | 0.157405 | 0.152235 |
| 43–45 N | main | 208 | 11 | Low CNN | 0.4710 | 0.4015 to 0.5299 | 0.154142 | 0.149298 |
| 43–45 N | 2000 m | 172 | 11 | ERA5 total | 0.5000 | 0.5000 to 0.5000 | — | — |
| 43–45 N | 2000 m | 172 | 11 | Prior all-cloud CNN | 0.5101 | 0.4101 to 0.6315 | — | — |
| 43–45 N | 2000 m | 172 | 11 | Logistic | 0.5511 | 0.4624 to 0.6560 | — | — |
| 43–45 N | 2000 m | 172 | 11 | Tree | 0.5357 | 0.4667 to 0.6378 | — | — |
| 43–45 N | 2000 m | 172 | 11 | Low CNN | 0.5133 | 0.4152 to 0.6335 | — | — |
| 43–45 N | shared | 197 | 11 | ERA5 total | 0.5000 | 0.5000 to 0.5000 | — | — |
| 43–45 N | shared | 197 | 11 | Prior all-cloud CNN | 0.4836 | 0.4164 to 0.5375 | — | — |
| 43–45 N | shared | 197 | 11 | Logistic | 0.5237 | 0.4716 to 0.5837 | — | — |
| 43–45 N | shared | 197 | 11 | Tree | 0.4871 | 0.4529 to 0.5223 | — | — |
| 43–45 N | shared | 197 | 11 | Low CNN | 0.4673 | 0.4019 to 0.5204 | — | — |

Secondary screens are test-only. Shared requires the same coarse low-top screen on clear and cloudy pixels. Conditional pooled Brier cannot establish unconditional low-cloud calibration. The earlier all-cloud CNN is evaluated on identical pixels. Low CNN minus prior within-cell AUC intervals span zero in both regions. Logistic has the strongest within-cell rank scores and smallest centered error in both, with support above chance only in the first. No evidence supporting deployment for 90 m cloud immersion.
