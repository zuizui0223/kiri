# ML-v0.34 — tagged MW/AW lexical bridge and geographically separate overlap

## V0.33 result
Run 49092703305 succeeded (artifact 16667018658). Of 550
old fog positives, the first diagnostic blocker was lexical
weather parsing for 534 (97.1%), source identity 13, exact
time 1, report type 1, weather semantics 1. Decimal-only
normalization recovered none. Raw successor manual values
include FG:45, FG:46, FG:44; automated AW includes FG:30,
FG:35, FG:34; AU includes FG:2 and FZFG:2. These are different
families and must not share a numeric-code interpretation.
The extracted main NOAA PDF (18 pages) confirms visibility
in km, distinguishes manual MW, automated sensor AW and
automated AU fields, and refers present-weather semantics
to ghcnh-present-weather-elements.pdf, source codes to
ghcnh-source-list.pdf. QC is source-dependent. The subordinate
documents have not yet been reviewed.

## V0.34 protocol
Recover the two specifically referenced NOAA PDFs and the
main documentation from official archive paths; archive
bytes, SHA256, page-preserving text and relevant excerpts.
If unavailable, retain errors; do not infer documentation
approval from empirical matches.

Compare one fixed lexical hypothesis to the unchanged V0.32
candidate: for single MW/AW strings of form uppercase weather
tag (optionally +/-) colon one/two-digit number, extract
the integer suffix only when <99. Do not map AU into MW/AW.
Keep every other rule unchanged: strict geometry, same source
and report type, explicit or metadata-verified source alias,
provisional legacy-like QC, unknown on conflicting fields,
visibility km*1000, original MW/AW positive and ambiguous
sets, same nominal hour/20 minute limit. The prefix itself
does not establish code semantics. This candidate remains
diagnostic until the relevant codebook has been reviewed.

Replay the fixed 14 discovery stations and 39097 old night
reports/550 positives (original candidate 29580 joint, zero
positive recovery). Select a separate geography-only overlap
cohort from the 353 unique crosswalk candidates in V0.31,
exclude the 14 discovery IDs and all their 2-degree blocks,
reject duplicate successor IDs. One site per 2-degree block,
elevation band priority, deterministic hash, max 4 high
(>=1500m), 2 mid and 2 low per zone/band, overall max 72.
No outcome-based selection or replacement. Require >=20
metadata sites/5 zones to start. All are from the 2024 source
network, so independent of the discovery stations for decoder
testing, not an independent model-evaluation panel.

Re-fetch full 2024 legacy and successor records at the new
sites, replay source timestamps, geometry and fog endpoints.
Compare original and suffix candidates on identical old
report denominators, exact time/type primary, hourly
secondary. Preserve every old positive including unknown,
false positives, newly known old-unknown and missing negatives;
report both pooled and equal-positive-site recovery. Also
construct all 8784 nominal 2024 hours, retain night hours
and both old-only and successor-only known states. Report
site-frequency discrepancies on common-rate and >=70% both
coverage cohorts. These are observed report-rate differences,
not physical fog truth. Keep all acquisition failures in
the planned denominator.

No 2025 labels or model evaluation in this run. Positive
overlap recovery is necessary but not sufficient for production
migration; codebook semantics and QC review, source-specific
comparison, sufficient mountain support and denominator
consistency still required. No threshold selection, model fit,
weather retrieval or ecological raster release.
