# Does wind-aligned terrain predict which side clouds over on unused dates?

[Pre-analysis criteria](WIND_HOLDOUT.md) · [Initial observations](WIND_PATH_RESULTS.md) · [Satellite acquisition](https://github.com/zuizui0223/kiri/actions/runs/49949251092) · [Test](https://github.com/zuizui0223/kiri/actions/runs/49949467969) · [Metrics](evidence/wind_holdout.json)

Same four Appalachian boxes, 36 previously unused 18 UTC dates in 2024. Among 25553 reversed comparisons, 11519 switched sides across 10027 distinct pixel pairs, 132 cells, 30 contributing dates and 82 date combinations. The 10 km assignment test conditions on a switch having occurred. Assign A to the date with larger A-minus-B terrain score, ties half. Original exploratory 62.12%, replication 60.15 (51.89 to 68.41)%. Equal pixel pairs 56.97%, raw comparisons 57.05%, equal cells 55.06%. 

| Score | Assignment % (95%) | Downwind % | Crosswind % | Difference from rise, pp (95%) | Single-date % across reversals |
|---|---:|---:|---:|---:|---:|
| rise_10 | 60.15 (51.89 to 68.41) | 46.14 | 49.28 | reference | 49.63 (43.44 to 55.82) |
| rise_5 | 58.36 (49.10 to 67.62) | 43.27 | 51.03 | reference | 52.24 (46.19 to 58.29) |
| penalty_10 | 56.09 (46.66 to 65.52) | 45.44 | 51.09 | -4.06 (-10.08 to 1.95) | 52.02 (46.24 to 57.80) |
| penalty_5 | 59.53 (51.27 to 67.78) | 42.77 | 48.72 | 1.17 (-3.30 to 5.64) | 53.56 (47.67 to 59.45) |
| ridge_10 | 57.67 (46.35 to 69.00) | 41.55 | 52.30 | -2.48 (-10.75 to 5.78) | 51.00 (45.23 to 56.76) |
| ridge_5 | 57.42 (48.55 to 66.29) | 41.77 | 50.70 | -0.94 (-6.88 to 5.00) | 51.40 (45.30 to 57.49) |

Rise uses the lowest sampled terrain upwind, including the endpoint. Penalty subtracts cumulative descent from that minimum to the target. Ridge subtracts the tallest positive upstream height excess over the endpoint (extra diagnostic). Numbers in score names are km. Each cell receives equal weight within date pair, then each date pair receives equal weight. Approximate 95% intervals delete each date with all linked comparisons, conditional on geography. No multiplicity adjustment.

Cloud switched on 51.92% of reversed vs 46.13% of stable-wind comparisons (n=88098 stable), difference 5.78 (-5.60 to 17.16) pp. Conditional on exactly one low liquid and one clear mask on both dates. A coarse cloud-top screen, uncorrected parallax, spatially shared surface winds and repeated sites limit inference. No tracking of individual clouds, no direct fog or frequency validation, no map changes. JSON follows WIND_PATH_RESULTS, with delta_vs_rise for paired assignment differences.

**Decision.** The prespecified conditional ordering replicated above chance. Leaving out each box yielded 58.57–61.02%. Upwind minus crosswind was +10.88 pp (0.02 to 21.74), upwind minus downwind +14.01 pp (−3.64 to 31.66). Terrain-preference switching showed no raw separation in actual switch rates (44.78% vs 45.34% when preference stayed, excluding tied scores). Neither penalty demonstrated incremental value. Retain 10 km relief for research on within-pair contrasts only. Test spatial frequency prediction separately before any product use.
