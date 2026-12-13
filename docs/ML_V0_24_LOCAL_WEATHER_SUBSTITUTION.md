# ML-v0.24 — local weather substitution at fixed observation hours

## V0.23 completed

Run 49079462280 succeeded (artifact 16661457274). Fixed 54 sites,
18 zones; common disjoint reference on 269 days. On the same
48-day weather calendar, six-hour phase 0 -> hourly RMSE:
surface .0210525 -> .0202740 (3.7%); static geometry .0178925 ->
.0171662 (4.1%); matched observed sample .0117128 -> .0078569
(32.9%). Median night slots 84 -> 528. Rank .35988 -> .47058,
.48276 -> .49366, .64462 -> .75249 respectively. Surface and
observed phase0 MSE gains have positive zone intervals, static
geometry gain interval [-.00000796,.00007650] includes zero.
All six fixed phase comparisons favor hourly observed RMSE point
estimates, not every interval; hourly models do not beat all
six-hour phases. 47 new-block sites show similar pattern.
This is a retrospective temporal-density comparison of surface
and static geometry models, not dense dynamic vertical models.

## V0.24 fixed diagnostic

Investigate whether the model's large same-hour discrepancy
reflects coarse reanalysis representation of local surface
weather. Reuse identical V0.23 hourly night calendar, 54 sites,
frozen 2024 surface HGB and static geometry HGB, original
static offsets, 50% training-rate shrinkage, disjoint 269-day
reference. Re-fetch 54 NOAA ISD station-year CSVs only for the
TMP/DEW/WND fields. Reproduce original routine report selection
(FM12/FM15, <=20min nearest nominal hour), strict geometry,
actual archived time and decoded fog label, before weather
QC. Reject conflicting exact report weather duplicates; retain
missing fields, no new sites or selection by outcome. Replay
original ERA5 scores and observed matched denominators.

Compare on common finite local and ERA5 weather and known
binary report labels: native surface predictors; replace
temperature and dewpoint depression jointly; replace wind
speed only; replace all three. Do not retrain/calibrate the
model on observations. Hold height offset and solar-hour
features unchanged. Report ERA5-local weather RMSE and bias,
event AUC, within-station AUC, Brier skill and paired
site/day/block Brier gains. Same-hour observed-rate and
disjoint-reference site frequency errors on the identical
complete report slots (>=30 matched, >=80% of original
hourly matched labels). Gate >=30 sites/5 zones/5 positive
reference sites, no gate relaxation; 47 new-block sensitivity.

Observed current weather can be affected by fog, and may
have entered ERA5 assimilation. Substitution uses potentially
off-distribution inputs and measured wind height may differ.
It is not a prospective fog predictor, causal mediation
analysis or an upper bound on prediction skill. If substitution
improves skill, it indicates possible value of better local
weather representation under these fixed models; failure does
not prove an irreducible physical model error. No annual
physical fog, fine-grid or ecological exposure release.
