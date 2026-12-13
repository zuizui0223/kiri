# ML-v0.10 — can ERA5 represent the observed local antecedent thermodynamic contrast?

## Completed V0.9
Run 49058870933 (artifact 16652822762) completed. Broad heldout lag1:
108 events/13 pairs/11 blocks, equal-pair lower-temperature concordance
.72331 vs elevation .49208 and depression .59148. Fitted temperature +
depression improved over depression by .13070, block sensitivity interval
[.06477,.21383]. Among 11 switching pairs, equal-pair within-pair AUC for
temperature .71703 vs static elevation .5. Two-lag dynamics added only .00385
over T+depression on broad support, interval includes zero. Strict 53
matched cases: HGB .60377, half physical/HGB .65094, lower observed T
.61321; observed T versus half mixture -.03774, both intervals include zero.
On 50 two-lag pairs, dynamic .66 vs half mixture .69. No established
increment above existing strict model; temperature association is not a
causal mechanism or deployable prediction. Broad and strict weighting differ.

## Fixed thermodynamic representability test
Use the exact 53 lag1 and 50 two-lag strict pairs from V0.9.
Build unique station-time queries from original antecedent report coordinates
for lag1/lag3 only. No observed labels or meteorological values in the
weather-query table. Retrieve actual ERA5 native .25-degree 2m T/Td at those
timestamps (four disjoint time shards). Verify dimensions, units, grid and
coordinates. Compare nearest grid, periodic bilinear interpolation,
fixed within-cell elevation lapse contrasts (6.5K/km T, 1.8K/km Td), and
optional bilinear temperature/height correction using independently verified
static surface geopotential (maximum absolute height difference 500m).
No substitute for missing or ambiguous surface geopotential. No fitted
coefficients or observed temperatures as predictors. No selection by observed
contrast magnitude. Reproduce request keys and original pair support, retain
failures and common support; restrict primary comparisons to actual same
native column at lag(s). Compare actual A-B temperature, dewpoint, depression
and 3-to-1-hour changes to modeled contrasts; RMSE/MAE, RMS amplitude,
sign agreement (observed |contrast|>.1K, predicted ties half), Spearman.
Evaluate fixed lower-T/lower-depression ranking on exactly the same pairs
against observed antecedent and archived HGB/mixture. Day/block separate
cluster intervals and original conditional pair gate. If model contrast is
zero, report as zero resolution, not missing. This is a retrospective
measurement audit, not local forecast or annual fog validation. No fitting or
new ecological release; parallel V0.56–59 mountain and persistence work
unchanged.
