# Regional fog frequency under fixed V1.8.1 ranks

[Plan](../hold181-plan.md) · [06 JST extraction](https://github.com/zuizui0223/kiri/actions/runs/52259813954) · [Validation](https://github.com/zuizui0223/kiri/actions/runs/52260062181) · [Code](../../../scripts/hold181.py)

No evidence of simultaneous improvement. Keep the product unchanged. The ISD and METAR stations were used in earlier investigations. Holdout applies to calibration in this run only. Geographic groups approximate mountain regions, with only two multi-site mountain groups and five singletons. Airport catchments are a separate diagnostic, excluding outside stations.

Use the previous daytime sample (09/12/15 JST) plus a separate 06 JST sensitivity and pooled four-hour analysis on days 3/10/17/24, May–October from August 2023 through October 2025 as available. ISD ends August 2025. Require 12 months and at least 30 reports per requested hour on average, plus coverage of 12 dawn months for dawn/pooled. Matsumoto airport lacks dawn coverage. Average monthly frequencies equally. Other dates evaluate identical predictions at the same held-out sites. A fold excludes the test group and any group with a site within 125 km of a test site. Radius zero still excludes the whole group.

ERA uses the previous site model with RH, liquid and base. RHbase omits liquid. Regional fits the same nonnegative ridge procedure to group means of RH and cloud-base proximity with equal group weights and predicted frequency bounded to 0.0001–99.9999 percent. Rank allocates that mean in proportion to Kiri total. Corrected estimates pressure hydrostatically and temperature with a fixed 6.5 K/km lapse rate from the nearest above-model-ground level. Approximate liquid after parcel adjustment by positive excess total water over local saturation specific humidity. Weight liquid by saturation proximity. Project the resulting weights onto Kiri order with isotonic regression and mix normalized weights equally with normalized Kiri. Assertions check order and the station-average constraint. These assumptions are diagnostic, particularly for inversions and valleys below model terrain.

| ISD target | ERA MAE (pp) | Corrected MAE | ERA within-group concordance | Corrected | Pairs |
|---|---:|---:|---:|---:|---:|
| Day sampled | 2.088 | 2.062 | NA | NA | 0 |
| Day other | 1.589 | 1.570 | 1 | 0 | 2 |
| Dawn sampled | 2.902 | 2.855 | 0.5 | 0 | 1 |
| Dawn other | 1.467 | 1.615 | 0.5 | 0 | 2 |
| Pooled sampled | 2.309 | 2.316 | 0.5 | 0 | 1 |
| Pooled other | 1.733 | 1.707 | 0.5 | 0 | 2 |

Exclude observed ties and score predicted ties as half. Pooled other pairs were both ERA ties. Observed Matsumoto exceeded Takayama and Iida exceeded Suwa. Both Kiri orders were reversed. Correcting the gaps left aggregate MAE unchanged versus rank alone because both predictions in each pair were above both observations. Without the buffer pooled other MAE worsened from 0.982 to 1.125 pp. In 48 auxiliary airports on other dates MAE rose from 0.2003 to 0.2017 pp and concordance fell from 76.9% to 57.7% across 26 pairs. No independent replication is implied by overlapping samples or pairs.

scores.csv includes pooled cross-site Spearman rho separately from within-group concordance. predictions.csv holds percent frequencies and fractional Kiri totals. See folds.csv for training support and pairs.csv for all comparable pairs.
