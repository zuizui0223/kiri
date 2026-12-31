# RF32 / RF32c results — independent observation-period transfer

2026-12-31 JST. [RF32 Actions](https://github.com/zuizui0223/kiri/actions/runs/52884913469) and [RF32c Actions](https://github.com/zuizui0223/kiri/actions/runs/52885715030) both completed successfully; artifacts `rf32-observed-period-results` and `rf32c-seasonal-diurnal-validation`. All 3,152 scheduled site-times were present. Released v1.2 **unchanged**. Prediction values are percentages below; errors percentage points. No external labels entered coefficient fitting.

## Observation-period aggregate results

| Arm | Oyama 2009–2019 (observed 30.0%) | Akagi 2009–2016 (observed 14.34%) | Oyama 2019 (observed 35.0%) |
|---|---:|---:|---:|
| Period-matched unchanged core | 0.98 | 13.41 | 4.43 |
| Direct point elevation | 5.63 | 13.40 | 0.42 |
| Coarse elevation correction | 3.05 | 7.58 | 8.43 |
| 90 m subgrid elevation | **0.32** | **5.76** | 5.09 |
| Cloud only | 4.98 | 7.61 | 10.35 |
| Conditional contact switch | 2.27 | 6.57 | 7.64 |
| Switch warm/day only | 0.46 | 11.77 | 4.91 |

Unlike the previous climatological aggregate comparison, the main comparator uses the *same* sampled ERA5 timestamps and survey exposure weighting. The separate released climatological normal has errors 3.34 and 15.46, not a period-matched comparator. Subgrid-only improves the two long-term aggregates, and Akagi mean yearly MAE improves 13.54 to 5.86, versus 6.67 for the switch. On both individual draws the subgrid-only errors are smaller than coarse; at Oyama 2019 individual-draw coarse errors are 1.12 and 7.75, showing sampling sensitivity, while the subgrid error is worse in both draws. The all-year switch does not beat subgrid in either long-term aggregate, and worsens Oyama relative to unchanged core. 

## Additional truly time-specific observations

Source: [Oyama thesis, Figure 2.3 (PDF page 53, printed page 48)](https://waseda.repo.nii.ac.jp/record/2002460/files/Honbun-9522.pdf). [Figure source audit](https://github.com/zuizui0223/kiri/actions/runs/52885272277). Grey fog and fog+rain categories were digitized separately from rain-only, using published graph pixels, before the RF32 output was examined. All 96 hourly quarter values and four printed average bars are stored in `data/realfog32_oyama_2019_digitized.csv` (hour=-1 means average bar). All quarterly means agree within 0.5 pp with printed average bars, and day-weighted annual mean 34.88% matches published 35%. These are approximate digitized aggregate observations, not raw timed labels. RF32c compared the 32 common 3-hour JST bins without refitting. Each condition has six model samples (two dates/month); errors are strongly affected by sparse weather sampling.

| Quarter/hour MAE (pp) | Unchanged core | Subgrid elevation | Cloud only | Contact switch | Warm/day-only switch |
|---|---:|---:|---:|---:|---:|
| Overall | 11.88 | 11.91 | 12.56 | 12.17 | 11.71 |
| Jan–Mar | 6.62 | 6.78 | 7.87 | 7.32 | 6.62 |
| Apr–Jun | 8.14 | 8.08 | 8.35 | 8.09 | 8.29 |
| Jul–Sep | 8.68 | 8.07 | **4.29** | 6.00 | 7.57 |
| Oct–Dec | 24.08 | 24.69 | 29.74 | 27.25 | 24.36 |
| Day (9/12/15 JST) | 11.07 | 10.96 | 10.58 | 10.80 | 10.61 |
| Night (0/3/21 JST) | 12.73 | 12.77 | 13.61 | 13.06 | 12.73 |

Most consequential mismatch is Oct–Dec: observed mean 53.0% across the eight common hours versus 28.9% unchanged core, 28.3% subgrid, 23.3% cloud and 25.7% switch. Direct point elevation increases to 33.9% but still misses. Observed night minus day contrast is 9.49, 2.17, 12.20, 14.91 pp in Q1..Q4; switch gives 1.19, 8.89, 8.34, 2.50 pp. Thus it does not fix the winter/autumn diurnal signal. Jul–Sep cloud-only improvement is real on these sampled conditions, but season difference is post-hoc and needs independent replication.

## Decision

Do not modify or roll back v1.2. Carry forward subgrid elevation as a long-term *candidate*, not a validated all-season map improvement. Do not extend the RF31b contact gate uniformly to nights/cold season. The next diagnostic is denser 2019 Oyama weather sampling (every day in the eight product bins, retaining exact observation dates), separate wet/dry and saturated cloud-layer persistence and seasonal/nighttime thermodynamic or wind-lift regimes, and independent held-out seasonal validation rather than fitting the 32 figure cells to force agreement. Akagi sensor is not interchangeable with visibility and exact downtime timestamps are missing. No claim of improved geographic transfer to other unseen mountain ranges from two sites, or of updated Tateyama validation.
