# ML-v0.30 — new historical year and mountain exposure validation

## V0.29 completed
Run 49088042884 succeeded. Paired deletion of one of the 23
source zones, with target-zone exclusion, preserves positive
MSE gain for both static geometry and full score in all
23/23 perturbations for 2016 and 2018. For 2017 only 1/23
static and 3/23 full gains are positive. All-source 300
paired source-cluster bootstrap gains positive for static
207/300 (2016), 138/300 (2017), 190/300 (2018); full
204/300, 173/300, 187/300. Source-only quantiles cross zero
for all comparisons. No blocked draws. Thus the two positive
years are robust to deletion of a single source region but
not to arbitrary changes in source-region composition.
These are fixed-target sensitivities, not new replication.

## V0.30 fixed new test
Stop further model selection and sensitivity loops on
2016–18. Test frozen V0.27 2019 dense/sparse site learners
and original frozen 2024 event learners in 2025, a new
historical target year for this ML branch. Use public NOAA
ISD station inventory and metadata for complete calendar
year availability. Exclude all listed prior plans/blocks
(2016–19), V0.16 archived prior exclusion lists, actual 2024
source rows, their metadata blocks, and original regional
training region. One station per 2-degree block, prioritize
higher elevation band, then deterministic SHA256 rank,
fixed caps per 30x60 degree zone: high >=1500m 24, mid
500–1499m 8, low <500m 6. No selection by fog frequency or
weather. No replacement or relaxation if support fails.

Same fixed 192 nominal UTC slots (48 dates), nominal solar
elevation <=-5 degrees. Reference: all nominal night hours
on remaining 317 dates, with identical strict station
geometry tolerance (.001 degrees/10 m) and routine ISD
classification. Before ERA5 acquisition require >=80%
successful station-year retrieval, at least 30 reference
eligible high-elevation sites, five zones, five positive
reference sites. Reference eligibility unchanged >=70%
known and >=10 months with >=50% known labels. If metadata
cannot support 30 high sites/5 zones, do not acquire labels.
Coverage gating is explicit and not selection of positive
sites. All metadata-selected sites remain in denominator.

If support passes, acquire the original 18-level ERA5 and
surface weather for every planned query with no labels.
If the archive lacks 2025 weather or weather support is
insufficient, report a blocked test; do not substitute a
different year. Reconstruct V0.21/V0.27 feature set and
common-support mask exactly, fixed static height offset
and 50:50 shrinkage. Apply V0.27 frozen sparse/dense source
site models without refitting, including the frozen
exclude-target-zone fits. Score predictions before joining
reference outcomes. Primary >=1500 m, all/mid/low secondary,
>=80% weather coverage and original >=30 sites/5 zones/
5 positive sites gate. Report MSE gain/interval, RMSE/rank,
zone concentration, leave-one-target-zone influence,
missing-report bounds and identifiable pair ordering.
Primary comparison sparse versus dense training for
static-geometry score, full-score contrast secondary.
No target tuning or choosing winning models. The reference
is a finite observed night-report frequency, not physical
annual fog exposure, and selected dense station sites
are not a globally representative mountain raster.
