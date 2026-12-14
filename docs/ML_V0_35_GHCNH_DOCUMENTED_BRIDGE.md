# V0.35: documented weather parsing and source-specific quality control

## Why this correction is required

V0.34 completed in [run 49177896337](https://github.com/zuizui0223/kiri/actions/runs/49177896337).
The tagged MW/AW suffix correction recovered 535/550 old fog positives at the
14 discovery sites and 2,967/2,980 at 27 additional sites. Exact-time jointly
known labels agreed at all 35,613 and 71,507 reports, respectively. These are
archive agreement statistics conditional on retained observations, not model
prediction accuracy. Two of 29 planned additional station files returned 404;
they remain in the acquisition denominator. The additional cohort contains
only three sites at or above 1,500 m and comes from the previously used 2024
source network. It is a decoder comparison, not an independent mountain test.

Review of NOAA's full official codebooks supports the weather-format repair
but shows that a single accepted QC set is inappropriate across sources.
The same code 5 means QC passed for source 343, but removed for 220/223.

## Fixed documented policy

| Field/source | Accepted values | Reason |
|---|---|---|
| MW | Exact Table 5(a) tokens, converted within MW | No generic suffix inference |
| AW | Exact Table 5(b) tokens, converted within AW | Includes TS-HAIL:93 and TS+HAIL:96 |
| AU | No conversion | Different subcode/descriptor system |
| Visibility/weather QC, source 343 | 0, 1, 4, 5 | Passed gross or all checks under the legacy source policy |
| Visibility/weather QC, source 220 or 223 | 1 | Good; 0 unchecked, 4 calculated, 5 removed are excluded |
| Other sources, including 999 | Unsupported | No inherited QC semantics |
| Weather code 99 | Excluded | Preserves the original endpoint's <99 rule; NOAA does list real weather at 99 |

This is a conservative documented subset, not a claim that calculated or
unchecked values are necessarily wrong. The existing same-source-station,
same-source-code, same-report-type, geometry and visibility limits remain.
Unknown/invalid nonblank weather never becomes an absent-weather negative.
The original visibility and fog definition, model fits, training samples and
prediction thresholds are unchanged.

## Evidence and provenance

Official NOAA documents, frozen in V0.34 artifact 16702083526:

- [Main manual](https://noaa-ghcnh-pds.s3.amazonaws.com/hourly/doc/ghcnh_DOCUMENTATION.pdf),
  pages 6-7 and 12-13; SHA256 `df5694efdc2d498f006a343165bae65701d14809174b9bed660149bd4fe591b7`.
- [Present-weather table](https://noaa-ghcnh-pds.s3.amazonaws.com/hourly/doc/ghcnh-present-weather-elements.pdf),
  Table 5(a-c); SHA256 `55f9c98b473a0885a378259b563390e78308a671bbaff0ec8670f68cea1814dc`.
- [Source list](https://noaa-ghcnh-pds.s3.amazonaws.com/hourly/doc/ghcnh-source-list.pdf),
  pages 2 and 14; SHA256 `4f6a18c0b18825f28e72af04cc3a2ac8a26bd7015910798d1a0cee2a114f689d`.
- [Version history](https://noaa-ghcnh-pds.s3.amazonaws.com/hourly/doc/ghcnh-version-updates.pdf),
  page 2, v1.1.0 dated 2026-03-10; SHA256 `dbbc3475685764b0f42351cb1c853f823127a1191573a59c24f14c0493136532`.
  It explicitly documents truncation from FG:45-Fog- to FG:45.

V0.35 validates actual archive STATION/Station_ID and original Year/time,
rather than trusting identifiers injected from request arguments. It keeps
original downloaded ISD/PSV response bytes in compressed form, uncompressed
SHA256, URL, ETag and Last-Modified. The original discovery subset retains
the already frozen V0.31 lossless relevant-field CSVs and their hashes.
Per-variable raw source and QC fields remain available in these archives.

## Replay and feasibility design

1. Use exactly the V0.34 14 + 29 planned station panel. Require all V0.34
   station-level count fields to replay at all 41 formerly acquired sites
   before accepting the new comparison. This is not a claim that every
   original dense report is unchanged: V0.34 did not freeze all raw bytes.
   All V0.25 source rows from these stations are
   checked for timestamp, geometry and old label agreement.
2. Compare V0.34 tagged decoding and documented source QC using identical
   archived observations. Report exact-time/type and nearest-hour outcomes,
   missing old positives, jointly known disagreement and full annual-night
   frequency differences including successor-only hours.
3. Retain raw inputs, source/QC counts, positive losses and disagreement
   traces, station failures, and all planned denominators.
4. Apply the documented decoder to the already selected 14 V0.31 stations'
   2025 files. This is an existing-site feasibility check. No new holdout is
   consumed and no model is scored. The dense reference uses night hours
   outside the 48 preselected sampling dates, >=70% known hours, and >=10
   months with >=50% known hours. Missing files remain missing.
5. A future independent mountain evaluation still needs >=30 eligible
   sites at >=1,500 m, >=5 zones, >=5 positive sites and >=80% retrieval,
   with all frozen site/block exclusions and weather-coverage gates.

The 10 decoder tests cover source-dependent QC, family/token mismatches,
blank versus invalid values, AU separation, actual station identity,
calendar mismatches and the year-end rounding boundary. The full weather
token list matches the archived PDF: 99 MW and 80 AW entries, including the
explicitly excluded code 99 entries.

## Completed local replay, 2026-12-14 JST

The same 41 of 43 stations replayed all V0.34 per-station count fields;
the same two successor files returned 404. The documented decoder gives:

| Exact-time/type result | Discovery | Additional cohort |
|---|---:|---:|
| Stations acquired / planned | 14 / 14 | 27 / 29 |
| Old fog-positive reports | 550 | 2,980 |
| Recovered positives | 535 (97.27%) | 2,715 (91.11%) |
| Old positives becoming unknown | 15 | 265 |
| Jointly known labels | 32,475 | 65,435 |
| Jointly known disagreements | 0 | 0 |
| Old known-label retention | 84.26% | 88.18% |

All 22 additional sites with old positive observations retain at least one
positive observation. Equal-positive-site mean recovery is 97.23%; pooled
91.11% is strongly influenced by one fog-rich mountain site. Of 252 newly
unknown positives relative to V0.34, all have directly traced source-223 QC4
exclusions: 174 visibility only, 53 weather only, 25 both. There are no token
rejection reasons in these 252 cases. Station 72613014755 contributes 241 of
them and 2,173/2,980 of the original positive reports. These are exclusions of
calculated values under the specified policy, not observed positive-to-negative
classification changes.

Nearest-hour matching has one positive/negative disagreement, as V0.34 did.
The old selected record was 2024-11-30 22:20 UTC with 1,400 m visibility;
the new selected record was 21:50 UTC with 900 m visibility and MW48. Both
round to 22:00. Exact-time matching has no disagreement. This traces a changed
selected observation time, not evidence of erroneous weather-token decoding.

Annual conditional report frequencies are not fully interchangeable. Among
15 additional sites with >=70% known night hours in both archives, frequency
RMSE is 0.006312 (0.631 percentage points). At the fog-rich mountain site,
the available-report frequency changes from 70.074% to 67.632% (-2.442
percentage points), despite passing this annual coverage screen. Coverage
alone does not prove that missing reports are ignorable. Keep the existing
unknown-label bounds and distinguish archive migration from physical truth.

The 2025 existing-site pilot has 13/14 available files; 8 sites in 7 zones meet
the frozen annual/monthly reference coverage requirements. Six of these have
positive reference reports, and only one is at >=1,500 m. This establishes
that documented sources can provide a full 2025 reference at some sites,
without admitting source 999. It does not establish the independent mountain
sample size or model skill; see the V0.36 metadata gate result.

Detailed summaries and source/QC loss traces accompany the workflow artifact.

## Completed CI replay

[Run 49179744650](https://github.com/zuizui0223/kiri/actions/runs/49179744650)
completed successfully on commit `d0790c49ae48df7560319988e23823897827c284`.
All ten decoder tests passed. The independent runner reproduced the local
station counts, documented recovery values, QC loss reasons and 2025 coverage
summary above. Artifact `physics-ml-ghcnh-documented-v035` (ID 16703157917,
33,465,119 bytes) includes the original response archives, provenance, complete
station tables and diagnostic traces. Its ZIP SHA256 is
`b48b883c264a00bb4646f0e71df50ef3f572be9e578016dab416a7eb5758b0bb`.
