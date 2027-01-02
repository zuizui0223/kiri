# RF74 Rokko and RF75 matched observation protocol results

2027-01-02 JST. RF74 Rokko 24 weather shards and scoring completed successfully (original run overall marked failed only because the first core scoring job had the corrected Boolean-expression error). https://github.com/zuizui0223/kiri/actions/runs/53255046362 , artifact `rf74-rokko-results`. Corrected core: https://github.com/zuizui0223/kiri/actions/runs/53255179938 . Both RF75 jobs succeeded: https://github.com/zuizui0223/kiri/actions/runs/53255451842 , artifacts `rf75-matched-core-results`, `rf75-matched-rokko-results`.

## New independent Rokko literature observation

Measured annual LWC-based fog frequency 18.8% during April 2004–March 2005, threshold 0.017 g m−3 approximately equivalent to visibility <1km (Osaka University dissertation, Fig.4.7, pp44–45). Coordinates 34.757,135.229, height 800m; 90m DEM height 791.26m, method 1. No Rokko outcome used for fitting. RF75 script committed before RF74 Rokko correction scores returned.

| Arm | 1991–2020 weather pred (%) | MAE (pp) | 2004 warm weather pred (%) | MAE (pp) |
|---|---:|---:|---:|---:|
| v1.2 |12.790|6.010|12.790|6.010|
| RF74 support mixed analog geometry |12.281|6.519|12.281|6.519|
| RF74 support mixed analog full |12.203|6.597|12.190|6.610|
| RF75 point matched-range geometry |12.587|6.213|12.587|6.213|
| RF75 point matched-range full |12.591|6.209|12.584|6.216|
| Physics-only pool prior |13.118|5.682|13.121|5.679|
| Physics-only shallow prior |13.242|5.558|13.259|5.541|

Independent annual frequency remains underestimated. Shallow additive physics is the only arm with substantial directionally favorable improvement (0.45–0.47 pp) here. The correction affects only May–October 09/12/15; small annual change is expected. Normal vs 2004 feature differences are small in this experiment. **Not a matched-year reconstruction**: a v1.2 climatology is still the base, other months/clocks unmodified. LWC threshold is approximate optical visibility, not measured optical visibility.

## RF75 core (MAE, pp)

| Target | v1.2 | RF63, when available | RF74 mixed full | RF75 matched full | RF75 matched-range full | RF75 matched-range geo | physics-only shallow |
|---|---:|---:|---:|---:|---:|---:|---:|
| RF70 four mountain camera regions |9.228|4.522|5.073|4.998|6.535|6.320|10.680|
| Rausu camera |12.652|NA|11.755|12.005|12.072|10.522|16.884|
| Six lowvis stations |1.388|1.780|0.940|1.254|1.220|1.209|2.916|
| Six saturated-lowvis stations |1.454|1.729|0.928|1.243|1.261|1.250|3.018|
| Tsurugi historical lowvis |1.785|NA|8.807|2.035|1.785|1.785|1.418|
| Yashima retrospective |16.000|21.668|19.118|17.181|16.000|16.000|13.034|
| Sugadaira annual dry |0.560|NA|0.500|0.500|0.560|0.560|0.665|

Matched-protocol calibration and hard elevation support avoid the severe negative transfer at Tsurugi; but strict range guard simply abstains on Tsurugi, Yashima, and Sugadaira. It also discards potential valid camera transfer at high elevations (Northern Alps all outside held-fold camera height range). The strict guard is not a universally better model. RF74 mixed training improves the six station points, but cannot generalize to high mountain point or all camera areas. At Rokko the point-model weakens the negative bias relative to mixed, without improving v1.2. RF70 still best in its fixed validated region cohort, 3.877 pp.

## Interpretation and disposition

- Strongest repeatable negative result: the global learned negative bias reflects the training cohort (mostly camera elevation bands), not a generally applicable local fog bias. Similar physical covariates are insufficient to identify direction of the required correction in an unseen region. The protocol comparison is not proof that observation method causes the bias; spatial and terrain coverage differ.
- Positive direction: fixed shallow/non-cloud surface saturation addition improves independent site Rokko (MAE 6.010→5.558) and historical Tsurugi (1.785→1.418) plus retrospective Yashima (16.000→13.034). But it worsens Sugadaira and existing camera/lowvis validation cohorts. Do not select or release a universal shallow-addition rule from these retrospective comparisons.
- Next priority: direct intra-site hourly or monthly data, independent high-fog/low-fog points, and physical shallow-fog identification based on event duration and water supply rather than universal bias or broad geography. Rokko published monthly chart is a candidate for measurement with transparent digitization error, not a source of fabricated hourly labels. JMA fog-degree code requires official definition before reuse.
- Maintain v1.2 and RF63 unchanged; no new release.
