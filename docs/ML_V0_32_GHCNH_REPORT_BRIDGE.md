# ML-v0.32 — provisional report-state bridge on full 2024 overlap

## V0.31 completed
Run 49091078522, artifact 16666950394. Legacy 2025 inventory
12,778; 12,740 matching metadata rows, maximum END 20250828,
none through year end. Successor metadata 38,870 stations.
353/425 old source sites have unique strict-geometry candidates,
6 ambiguous. Fixed pilot 14 sites (2 >=1500m), all 14 files
2024 and 13/14 files 2025 fetched; all 13 2025 files contain
observations in every month, one 404. Full coverage still
unverified. Exact old USAF/WBAN visibility provenance at 197
original 2024 source report times on four stations; 197/197
raw values agree with original metres after multiplying by
1000. The other sources use WMO and ICAO aliases. Do not equate
these with the old station ID without verifying metadata.

## Fixed next audit
Reuse the exact 14 archived 2024 successor pilot files and
re-fetch full 2024 old ISD station-year files. Verify original
V0.25 source rows' station/time/geometry/fog identity. Restrict
comparison to routine old reports at night, strict geometry,
<=20min nominal-hour offsets. Primary match exact actual time
and routine report type; secondary nearest nominal hour.
Preserve all old routine rows as denominator. Retain absent
successor records and unknown labels. Do not compare only
jointly known rows.

Compare two source-identity scopes: explicit exact old
USAF/WBAN ID, or additionally WMO/ICAO alias supported by
the unique GHCNh station-list identity and old ISD metadata
(WMO matches 5-digit prefix plus 0; ICAO matches historical
metadata, strict old geometry and overlapping 2024 dates).
Reject ambiguous aliases. Observed source-code categories
343 exact ID, 220 WMO, 223 ICAO are fixed hypotheses,
not a verified exhaustive source-code dictionary.

Archive actual NOAA documentation objects and hashes from
the successor doc prefix. Official product page:
https://www.ncei.noaa.gov/products/global-historical-climatology-network-hourly
Official documentation link:
https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/doc/ghcnh_DOCUMENTATION.pdf
The PDF was not retrievable through the chat web reader;
do not claim its code definitions were reviewed.

For the empirical bridge ONLY, apply legacy-like raw numeric
MW/AW code hypotheses to same-source/same-report-type fields,
visibility km*1000, QC set {0,1,4,5} and fixed QC1 sensitivity.
Reject nonblank fields with conflicting provenance, unsupported
QC or nonnumeric/unrecognized codes. AU not decoded, retain
its presence. Do not promote any candidate to a production
label definition based on this pilot. Ambiguous duplicate
report keys become unknown. Record visibility agreement,
old/new known and unknown denominators, TP/FN/FP/TN, positive
recovery including missing old positives, specificity,
sensitivity on jointly known rows, newly known old-unknown
rows and site-specific counts. No tuning of thresholds,
no choosing the best candidate after inspection, no 2025
skill evaluation, no model refit or ecology-ready output.
Formal codebook review and an expanded frozen overlap test
are prerequisites to production migration.
