# V0.26 — observed fog calendar support and missing-label sensitivity

V0.25 (49064826359) recorder-string sensitivity was still running at protocol freeze. This analysis uses weather only. It is separate from the prior biological screening; no ecological thresholds are changed.

## Completed archive audit

Reconstructed original British V0.10 station-year ledger (512 rows), V0.19 extra station-years (276), V0.22 historical ledger (456). Verified supported rows' label counts, rate, coverage and bounds on the four/day UTC calendar (1460/1464 planned slots). Within the original 76-site longitudinal cohort there are exactly 552 supported consecutive-year transitions ending 2016–20 or 2022–24, 508 nonzero changes. Median absolute observed rate change .003592 (0.359 pp), median annual label coverage in this cohort .970548.

For known fog fraction p and label coverage c, allow the fog fraction of missing slots to differ from p by at most delta. Conditional possible full-frame mean [c*p+(1-c)*max(0,p-delta), c*p+(1-c)*min(1,p+delta)]. Delta=1 is the unrestricted missing binary-label bound. Non-overlapping intervals strictly identify the sign. Assumptions concern unknown labels, not misclassification, microclimate or confidence intervals; no claim that delta is estimated. Report the entire fixed sensitivity grid.

| Maximum missing-vs-known rate difference | Annual change signs identified /552 | Stable annual-climate British V0.14 pair signs identified in both periods /24 | Seasonal climate pairs /26 | Strong annual contrasts /18 |
|---|---:|---:|---:|---:|
| 0 | 508 | 24 | 26 | 18 |
| .001 | 497 | 24 | 26 | 18 |
| .005 | 478 | 23 | 26 | 18 |
| .01 | 465 | 22 | 24 | 18 |
| .02 | 438 | 20 | 22 | 17 |
| .05 | 387 | 15 | 14 | 13 |
| 1 | 15 | 0 | 0 | 0 |

51 stations with all ten supported years: Spearman rank correlation of equal-year mean 2015–20 vs 2021–24 = .897951. Among 1275 site pairs, 1260 have nonzero differences in both phases and 1101 of those recur in direction. With delta=.01, 1141 site-pair orders identifiable in both phases, 1026 concordant. Under unrestricted bounds only one site pair jointly identifiable. These are dependent site pairs, not independent trials. Stable rank of observed reporting-label means does not guarantee absolute spatial exposure under missing-not-at-random. V0.14 British pairs were selected for observed recurrence; above retention is not independent weather confirmation.

## Common-calendar replay

Freeze 552 annual transitions and all three original stable British pair schemes, use union of their station-year keys only. Reacquire actual NOAA ISD routine reports with original decoder, same geometry and four daily UTC times; verify exact archived labelled and positive counts for every station-year before using. Retain archive failures or count drift as unsupported, not zero. Cap 1000 station-years, six workers. No new fog events selected. Remove Feb29 and align by month/day/hour to 365-day calendar. For each annual transition compare the two years on identical slots known in both, requiring >=80% common overall coverage and >=75% within each of four hours/four seasons. Report support, direction agreement and median absolute difference from original observed changes.

For fixed spatial pairs, compare fog rates at high/low stations on common slots within each year, require all four years pass common support. Equal-year mean per period, preserve original orientation and report both-period directional retention. Additional strict sensitivity uses identical known slots across all eight station-years, same gates. No imputation, no change to original weather or biological gates, no station-level biological counts. Common calendar removes unequal observed timing from the comparison but is still conditional on report availability, and cannot establish all-hour or organism-level fog exposure. Only weather station IDs and aggregate weather estimates exported.
