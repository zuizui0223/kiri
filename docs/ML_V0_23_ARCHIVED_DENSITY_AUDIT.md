# ML-v0.23 — archived hourly versus six-hourly exposure on identical days

## V0.22 completed

Run 49079032866 succeeded (artifact 16661667112). Fixed 54 dense
2017 sites/18 zones. The direct half-full score has RMSE .017069
against disjoint observed reference, versus .009858 for observed
sparse sample. Same-hour model RMSE .019592. Mean squared error
components for the half-full score: reporting-mask shift .000001008,
same-hour model discrepancy .000383827, weather-mask shift zero,
calendar difference .000097179. The same-hour squared term is
3.95 times the calendar squared term; cross terms are signed
and sum to a negative correction, so do not interpret the
terms as independent percentages. All four fixed model variants
have larger same-hour squared discrepancy than calendar discrepancy.
47 new-block sensitivity agrees. On 31 clock-matched sites,
same-hour squared term .000285777 for full versus sample-day
.000070570 and month/clock composition .000010054; cross terms
remain important. Conditional on these observed report masks,
not evidence that missing labels are generally ignorable.

## V0.23 direct sampling-density diagnostic

V0.22 decomposition does not test what happens when actual
additional weather times are used. Reuse six V0.58 archived
2017 hourly surface-weather shards (49058648262), covering
48 days in two-day monthly windows. No new weather acquisition.
Use the original 54 V0.21 dense sites and original V0.21
192-slot design, then the separate 48-day calendar with 1152
hourly slots or one of six fixed six-hour phases. In particular
phase 0 has the same four UTC clock hours per day as the original
sparse design. Night only, same solar elevation rule.
The static height offset is frozen from the original sparse
calendar. Use the identical 2024-trained surface and static
geometry HGBs and fixed 50% training-rate shrinkage, replay
the original sparse weather mask and archived score means.
The dense archived fields lack full vertical profile inputs;
do not substitute these controls for the full physical model.

Reference all nominal night hours on the remaining 269 days,
excluding the union of both 48-day sampled calendars, regardless
of whether labels are available. Reproduce the strict ML geometry
matching and annual label counts. Require reference >=70%
known and >=10 months half known; common site support for all
designs >=80% weather coverage and >=30 matched observations.
Retain exclusions, no relaxation, and report support gate
>=30 sites/5 zones/5 positive sites; new-test-block subset.
Evaluate same-hour model error, disjoint reference RMSE, rank,
and paired zone-bootstrap gains for six-hour versus hourly
on identical days, and original versus phase0 for date placement.
Report all six phases, without selection. Observed sample
frequency is an empirical benchmark on matched report slots.
All data previously inspected; no new fitting, no claim about
dense dynamic profiles, annual physical fog or ecology release.
