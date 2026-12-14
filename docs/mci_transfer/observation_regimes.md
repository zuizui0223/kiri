# Observation reporting-regime and parser-correction audit

## Scope and immutable inputs

The original observations are retained from successful CI run **49274262057** at
`results/mci_transfer_ci/mci-transfer-observations/observations/observations.csv`.
The specification-corrected observations were regenerated locally at
`results/mci_transfer_corrected_local/observations/observations.csv`, using the exact original CI raw cache and frozen station plan.
This report compares every routine observation; it does not modify either dataset. Original model/physical results remain separate from the corrected replay.
Counts concern the frozen 3-hour target selection. Raw-file counts in the companion CSV have a different denominator.

## Full routine-row comparison

| Measure | Original CI | Specification-corrected |
|---|---:|---:|
| Selected routine rows | 115,386 | 115,386 |
| Known labels | 30,440 | 30,422 |
| Positive labels | 2,952 | 2,952 |
| Negative labels | 27,488 | 27,470 |
| Unknown labels | 84,946 | 84,964 |
| Rejected weather code/QC flag | 79 | 278 |

- Both files have unique and identical `station_id, slot` keys; no rows were added or removed.
- All non-weather fields are exactly equal, including original report time, source key, raw MW/AW strings, visibility, precipitation, position, height, report type and sampling metadata. No selected-source or tie-break change occurred in these data.
- The 80 station-year download ledger entries have identical URL, SHA256 and acquisition status; all 60 acquired raw CSV files were independently hashed and match the original ledger.
- **201 reports** change in one or more allowed derived fields: 199 reports containing undefined AW codes and two reports containing MW99. Of these, **20 label values** change: 19 negative → unknown, one unknown → negative. No positive label changes.
- Changed field counts are `y:20`, `label_reason:201`, `manual_weather_codes:2`, `automated_weather_codes:199`, `weather_reported:2`, `weather_code_available:201`, `weather_qc_rejected:199`. There are no other column changes.

| Station/year | Reports with derived-field changes | Label values changed | Negative → unknown | Unknown → negative |
|---|---:|---:|---:|---:|
| 06680099999 / 1995 | 175 | 2 | 2 | 0 |
| 06680099999 / 2005 | 1 | 0 | 0 | 0 |
| 06730099999 / 1995 | 24 | 17 | 17 | 0 |
| 85201099999 / 2015 | 1 | 1 | 0 | 1 |

The separate model panel is a fixed subsample of these routine records. Its counts must be reported from its own identity/relabel manifest; the 201/20 counts above must not be presented as panel counts.

## Official code-table correction applied

[NOAA ISD format documentation](https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf), printed pp. 31–33 and 105–107, defines **MW99 as heavy thunderstorm with hail** and **AW99 as tornado**. They are not general missing-weather sentinels. The original parser treated both as missing; the corrected parser accepts 99 only when the existing QC policy accepts it. Both observed code-99 cases here are MW99: Säntis 2005 remains unknown because low visibility without a current-fog code is not cloud truth; El Alto/La Paz station 85201099999 in 2015 changes from unknown to negative with valid visibility above the fog threshold.

The corrected parser also requires an AW code to occur in the official AW table. Codes absent from that table remain reported but rejected, preserving the raw string. It does not reinterpret them using the MW table. AW45 still denotes solid precipitation, AW47 freezing precipitation, and AW49 is undefined; MW45/47/49 describe fog states. Thus the correction is determined by the published source format, uniformly across regions and years. QC thresholds, fog criteria, station selection, model features and frozen evaluation protocol are unchanged. It is not a weather-regime-specific relabelling or a fitted response to held-out skill.

## Alps: the 1995 zero-positive result is not evidence of cloud absence

### Original CI observations

| Year | Selected rows | Positive | Negative | Unknown | Visibility missing/rejected | MW present | AW present |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1995 | 5579 | 0 | 675 | 4904 | 1751 | 0 | 2319 |
| 2005 | 5788 | 658 | 412 | 4718 | 1521 | 2092 | 0 |
| 2015 | 5793 | 659 | 478 | 4656 | 2257 | 1774 | 0 |
| 2018 | 5794 | 499 | 401 | 4894 | 3109 | 1441 | 0 |

### Specification-corrected observations

| Year | Selected rows | Positive | Negative | Unknown | Visibility missing/rejected | MW present | AW present |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1995 | 5579 | 0 | 656 | 4923 | 1751 | 0 | 2120 |
| 2005 | 5788 | 658 | 412 | 4718 | 1521 | 2093 | 0 |
| 2015 | 5793 | 659 | 478 | 4656 | 2257 | 1774 | 0 |
| 2018 | 5794 | 499 | 401 | 4894 | 3109 | 1441 | 0 |

Both Swiss station files contain only `AW1` in 1995 and only `MW1` in 2005, 2015 and 2018. Report type remains `FM-12` and source flag remains `4`. Raw 1995 AW counts include code 45: 357, code 47: 53 and code 49: 175 across the two stations; no AW30/32–35 occurs. Both the original and corrected runs therefore find zero explicit current-fog positives in 1995.

These values are consistent with a possible upstream field-mapping/reporting change, but the archive records do not establish the originating encoding or justify converting AW to MW. The official-domain correction removes unsupported codes; it does not resolve the historical AW/MW provenance question or validate a climate trend.

Availability also changes: the two raw station files grow from 5,598 rows in 1995 to 16,413 in 2005, 17,327 in 2015 and 17,359 in 2018, while selected target rows remain near 5,800. Most additional hourly reports lack visibility/current weather. Even on the fixed target grid, missing/rejected visibility rises from 1,751/5,579 (31.4%) in 1995 to 3,109/5,794 (53.7%) in 2018. Comparing labelled fractions therefore combines code semantics and changing observation support.

The third planned Alpine station, 07593099999, contributes no selected target rows: 1995/2015/2018 were not found, and 2005 has no routine target records. Neither missing reports nor unknown labels are cloud-free observations.

## Lhasa and Taiwan support

Lhasa results are unchanged by the source-format correction:

| Year | Selected rows | Positive | Negative | Unknown | Visibility missing/rejected | MW present | AW present |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1995 | 2710 | 0 | 397 | 2313 | 4 | 399 | 1 |
| 2005 | 2901 | 0 | 568 | 2333 | 0 | 569 | 0 |
| 2015 | 2915 | 0 | 226 | 2689 | 14 | 235 | 0 |
| 2018 | 2902 | 1 | 359 | 2542 | 9 | 367 | 0 |

Lhasa retains mostly complete visibility but sparse present-weather reporting; its unlabelled periods cannot be counted as cloud-free. Source flag 4 persists; almost all raw rows are FM-12 (one FM-15 in 2018). Station location history remains separately unresolved as documented in `MCI_OBSERVATION_SOURCE_AUDIT.md`.

Taiwan is also unchanged: only 1995 contributes data, with 3,605 selected rows, 475 positives, 1,135 negatives and 1,995 unknowns from Yushan and Sun Moon Lake. The frozen station metadata marks requested 2005/2015/2018 years outside its valid periods, so those years were not acquired and contain no evidence of presence or absence. Planned ID 59353099999 was not found in 1995. This source plan cannot support a temporal holdout test for Taiwan.

## Companion CSV and provenance

`observation_regimes.csv` now covers **all 80 planned station-years**, expanding the original 28-row regional audit. `original_*` and `corrected_*` columns hold each version's counts; shared `raw_*` columns describe the unchanged source file. It records acquisition status, all raw column names, source/report-type counts, complete AW/MW code and QC distributions, raw SHA256, key/source identity checks, label transitions and field-change counts. `changed_report_details` is a JSON list inside each CSV cell containing every changed report's slot, original time/source, raw weather and old/new derived-field values. These lists contain 201 reports in total, making the aggregate changes directly traceable.

Raw weather code distributions count field occurrences before QC; selected weather availability follows the relevant pipeline version. Unacquired files have blank raw fields, not a fabricated zero-observation series. The legacy `weather_qc_rejected` column covers both QC failure and undefined source-table codes.

| Input | SHA256 |
|---|---|
| Original observations | `852e8e33560bdadf9f4e5a8ff9ddc505ce5e50a064414ef84960e28d40ecdbbf` |
| Corrected observations | `43bb1b2dbfc4fe0a8c357c42d7f57ac09abec5481608c914fa745856ca5edb8f` |
| Original download ledger | `bbde5e9e918b2b2b99ea704b63b51fcb7ca57e40a3eca29b62fa4855c5a03836` |
| Corrected download ledger | `62a4f92997ef7737ce3aa3e36e64f7ccaa4de5585eb8fd6fc50e1080eb2b9519` |
| Specification-corrected parser | `61873ece8a21b235ae564923be16da2ed7d559a311b27013db3d4acfdd44f556` |

**Interpretation:** the source-format bugs are corrected and their effect is separated from the original CI results. Reporting-regime changes and observation gaps remain. These diagnostics do not establish actual cloud-frequency trends or 90 m canopy-immersion accuracy.
