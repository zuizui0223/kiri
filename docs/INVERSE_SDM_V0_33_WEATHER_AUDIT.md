# V0.33 — weather audit on the actual six UKBMS pairs and SQL repair status

The frozen V0.32 seasonal-stable matching comprises six disjoint pairs, identical to the annual-stable matching. Audit their exact weather keys using V0.32 artifact 16659787404, V0.10 British weather 16634880881, V0.19 expanded weather 16648102350 and V0.22 historical weather 16654200417. Direct calculation from the downloaded ledgers, not a new biological fit. Supported historical years only, same years for both endpoints. Orient by the sign of the archived 2021–22 difference, which is also the 2023–24 sign. Values in percentage points, original pair table order (station IDs remain in the public weather artifact):

| Pair | Common 2015–20 years | 2015–20 oriented | 2021–22 oriented | 2023–24 oriented | Minimum recent coverage |
|---|---:|---:|---:|---:|---:|
| 1 | 5 | 1.002292 | .730629 | .601798 | .929645 |
| 2 | 3 | .746895 | 1.283330 | .007397 | .903689 |
| 3 | 5 | .491454 | .920583 | .568755 | .882514 |
| 4 | 6 | .967207 | 1.148213 | .853435 | .938525 |
| 5 | 5 | .294731 | .325704 | .788573 | .935792 |
| 6 | 6 | .578020 | 1.034930 | .817439 | .911202 |

All six historically align, conditional on available years and retrospective selection on recent stability. Pair 2 has extremely small late contrast. Using V0.26 missing-vs-known label-rate bound delta and equal-year averaging over jointly supported years, count pairs whose orientation is strictly identified in both recent periods and all three periods respectively:
- delta=0: 6,6
- delta=.001,.005,.01,.02,.05: 5,5 in each case
- delta=1: 0,0

Calculation: for observed rate p, coverage c, lower c*p+(1-c)*max(0,p-delta) and upper c*p+(1-c)*min(1,p+delta). For each pair orient high-minus-low; average lower_high-minus-upper_low over jointly supported years. Require lower>1e-12 in each phase and >=3 common historical years. Do not infer true fog uncertainty or reselect the biological pairs. No post-hoc pair deletion used to claim a new species result. Historical orientation does not resolve reporting bias, habitat differences, or differences between GBIF and standardized indices.

V0.33 initial 49076139747 failed after correct pair and DEM acquisition (519 cells), SQL parser near name. Repair 0ff5b25b adds full in-memory query regression and global focal key check, then the regression caught another reserved aggregate alias days before real query execution (49079013092). ae2b554c quotes output aliases. Rerun 49079089917 passed both algebraic and full SQL regression tests and entered real snapshot query. At this checkpoint no real V0.33 biological result yet. Same six pairs, same DEM/record support, source, dates and estimands; no gate changes.
