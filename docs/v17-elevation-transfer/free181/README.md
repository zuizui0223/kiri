# Releasing the within-region Kiri order for fog

[Plan](../free181-plan.md) · [Flow extraction](https://github.com/zuizui0223/kiri/actions/runs/52260574871) · [Scores](https://github.com/zuizui0223/kiri/actions/runs/52261043045) · [Code](../../../scripts/free181.py) · [Previous design](../hold181/)

**Decision** — The prespecified joint improvement over ERA5 did not occur. Keep the released map unchanged. These are previously studied stations held out from fitting by group, with an additional 125 km group buffer. Only two groups have multiple stations for the combined 06/09/12/15 JST evaluation. The other five are singletons. The alternate dates use the same predictions. All preceding hold181 MAE, correlation and concordance entries were reproduced.

## Other dates, nine ISD stations, 105 fog flags in 10,339 reports

| Model | MAE pp | Cross-site rho | Within-group concordance | Pair gap MAE pp |
|---|---:|---:|---:|---:|
| ERA5 | 1.733 | 0.245 | 0.5 | 0.369 |
| Fixed order | 1.707 | 0.159 | 0 | 0.498 |
| Free order, fixed mean | 1.707 | 0.218 | 0.5 | 0.519 |
| Fitted, free mean | 1.507 | 0.176 | 0.5 | 0.439 |

ERA tied both pairs and receives half credit. The two new models recover Iida above Suwa but still put Takayama above Matsumoto. Valley and transport proxies individually recover the first contrast and miss the second. Equal-mean reallocations leave station MAE unchanged here because both predictions exceed both observations within each pair. The localized corrections therefore cannot explain the MAE reduction relative to ERA. The fitted variant improves daytime MAE but worsens dawn MAE. Without the buffer, pooled other-date fitted MAE rises to 1.046 versus ERA 0.982. Auxiliary airport other dates give 21/26 correct for fitted versus 20/26 for ERA, with MAE 0.204 versus 0.200 pp. No robust transfer claim.

## Mechanisms and limits

Use Kiri total times cloud-base proximity and the mean of saturation and liquid proxies from hold181. Pooling combines small dewpoint depression, weak winds, surrounding ERA5 orography relative to the site, three-hour cooling and a positive pressure-level to surface temperature contrast. Transport combines wind speed, humidity, terrain rise and maximum liquid mixing ratio in the lowest model kilometre one grid cell upwind three hours earlier. These coarse proxies cannot resolve local drainage or true air trajectories.

Free allocation adds 0.01 to each component, divides by its group mean, averages normalized components and scales by the held-out RH/base regional estimate. Mean conservation is asserted. Single-component and leave-one-out variants use the same rule. Fitted adds all three proxies to the station ERA predictors via nonnegative ridge on training sites only and does not constrain the regional mean. Within-group concordance excludes observed ties. Gap error includes all within-group pairs. Inputs are pinned in the workflow and may expire.
