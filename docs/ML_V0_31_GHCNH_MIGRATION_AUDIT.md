# ML-v0.31 — GHCNh migration and legacy report identity audit

## V0.30 stopped at metadata gate
Run 49088477602 completed with the pre-specified gate false.
The 2025 legacy ISD inventory contained 12,778 station-year files,
but zero metadata sites covered the complete calendar year. No
stations selected, no labels or ERA5 retrieved, no skill estimates.
The exclusion lists contained 3,284 station IDs and 2,048 blocks.
This is a data availability failure, not evidence against the model.

NOAA's June 23, 2026 service-change notice states that ISD has no
updates beyond August 24, 2025 and recommends GHCNh:
https://www.nesdis.noaa.gov/news/service-location-change-integrated-surface-data-global-hourly
Official successor product:
https://www.ncei.noaa.gov/products/global-historical-climatology-network-hourly
Public archive:
https://registry.opendata.aws/noaa-ghcnh/

## Migration pilot
Keep the original 2025 full-year and dense reference eligibility
gates unchanged. Do not interpret an incomplete legacy year as a
full-year fog frequency. Before using GHCNh, audit the archive and
actual station identities in a small fixed overlap pilot.

Use the existing 2024 V0.25 source rows (16,266/425 stations),
retain sites with fixed coordinates, match successor station-list
coordinates within .001 degrees and 10m, reject ambiguous geometry
matches and duplicate successor matches. Select up to 12 distinct
geographic zones in each high/other elevation category using a
fixed hash rank, without selecting on any observed fog label.
Fetch 2024 and 2025 successor PSV station-year records for these
sites. Archive real headers, per-variable source IDs, report-type
and QC values, date and geometry coverage. Compare exact old
report times and explicit USAF/WBAN source IDs. For 2024 visibility,
re-fetch the original ISD records, verify the archived original
time/geometry/fog labels, compare the successor raw visibility
numeric values on unambiguous exact time matches under metre and
kilometre hypotheses. This is a unit diagnostic, not a validated
conversion. Missing source IDs or ambiguous rows remain unmatched.

The official GHCNh documentation is required to confirm units,
report type codes, QC flags, present-weather coding and variable-level
source harmonization. The previous binary fog rule cannot simply
be applied to harmonized columns. Do not issue any successor fog
labels, fit new models or evaluate skill in this pilot. A subsequent
matched-label bridge must demonstrate acceptable equivalence before
an independent 2025 validation, with explicit handling of changed
observation sources and coverage. No physical exposure or ecological
raster release.
