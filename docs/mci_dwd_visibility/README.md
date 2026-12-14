# DWD Brocken: hourly visibility source audit

## What is available

The DWD Climate Data Center historical release provides an openly downloadable,
nearly complete hourly visibility record for Brocken in 2020, including usable
high-visibility observations. This resolves a source-coverage question; it does
not establish the accuracy of MCI or turn all low visibility into fog. The
normalized source includes every UTC hour of the registered primary year 2020
and the secondary source-comparison year 2017, including absent observations.
No ERA5 extraction, model fitting, prediction, or model scoring is performed by
this source parser.

The original strict requirement of QN10 has **zero supported labels**. All
available observations in the two selected years carry QN3. DWD defines QN3 as
automatic control and correction, whereas QN10 means that quality control and
all corrections are finished. The separate QN3 diagnostic was registered after
inspection of source availability and the first source records, and before any
DWD model predictions or scores. It is not represented as a pre-observation
protocol. Both policies remain explicit columns; QN3 observations are never
silently promoted to QN10. See the frozen [base protocol](protocol.json) and
[QN3 addendum](qn3_diagnostic_addendum.json).

## Selection and provenance

Brocken was fixed from the requested mountain candidates using metadata, before
any observation values were read. The primary year was changed from the initial
suggestion of 2017 to 2020 solely because dated instrument-height metadata begins
in 2019. The year 2020 is inside the intended 1991–2020 target period. The 2017
record remains a source-regime and coverage comparison; it has no documented
observer height in this release and is not eligible for an atmospheric query.
No station or year was chosen using fog prevalence or model scores.

The metadata-only inventory also records Fichtelberg (01358), Zugspitze (05792),
and Hohenpeißenberg (02290). Their historical product filenames include the
target period, but their observation values and instrument-height histories
have not been evaluated here. They are not substitutes chosen after seeing the
Brocken results. Exact inventory records are in
[station_candidates.json](station_candidates.json).

Three exact DWD archives are fixed by URL, byte size, archive SHA256 and member
SHA256 in [source_manifest.json](source_manifest.json):

| Product | Fixed historical coverage in filename | Archive bytes |
|---|---|---:|
| Visibility, `VV` | 1975-07-01–2025-12-31 | 1,384,946 |
| Present weather, `WW` | 1975-07-01–2025-12-31 | 1,868,639 |
| Cloud layers, `CS` | 1975-07-01–2025-12-31 | 5,165,733 |

The collection descriptions are version **v24.03**. The historical directory is
the provider's quality-checked release; its use does not override the QN3 value
actually carried by a record. QN identifies a quality-control procedure/report
level, not an observed per-value QB flag. There is no QB column in these product
members. Parameter metadata explicitly specifies UTC for both selected years.
The parser retains native codes, raw values and QN values, and verifies the
metadata rather than using the host timezone.

DWD identifies SYNOP as the data origin. This is a separate distribution and
processing source from the earlier NOAA archive, but it must not be described
as an independent meteorological measurement if both distributions originate
from the same station report. Sensor and reporting changes also preclude using
the 2017/2020 difference as an unqualified climate trend.

Primary DWD documentation:

- [Hourly visibility description](https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/visibility/DESCRIPTION_obsgermany_climate_hourly_visibility_en.pdf)
- [Hourly weather-phenomena description](https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/weather_phenomena/DESCRIPTION_obsgermany_climate_hourly_weather_phenomena_en.pdf)
- [Hourly cloud-type description](https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/cloud_type/DESCRIPTION_obsgermany_climate_hourly_cloud_type_en.pdf)
- [Native weather-code definitions](https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/weather_phenomena/recent/Wetter_Beschreibung.txt)
- [Brocken visibility archive, including geographic and device metadata](https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/visibility/historical/stundenwerte_VV_00722_19750701_20251231_hist.zip)

## Location and the height eligible for a query

The station's geographic epoch active since 1997-10-16 specifies latitude
**51.7986° N**, longitude **10.6183° E**, and station altitude **1134.68 m**.
The FS11 visibility instrument has a documented height of **23 m above ground**,
giving a measurement altitude of **1157.68 m**. It is assigned only when the
record explicitly has visibility method `I` and exactly one dated FS11 epoch
is active. Method `P` is a human observation, and does not inherit the instrument
height. Missing or overlapping epochs also retain unknown measurement altitude.

The FS11 epochs intersecting 2020, inclusive of their published calendar dates,
are:

| Published start | Published end | Height above ground |
|---|---|---:|
| 2019-12-15 | 2020-01-01 | 23 m |
| 2020-01-06 | 2020-11-03 | 23 m |
| 2020-11-06 | 2020-12-13 | 23 m |

The metadata gives daily boundaries, not subdaily installation times. The gaps
are not filled. Of the 7,627 instrumental visibility records in 2020, 7,625 have
dated height support; two remain unsupported. All 729 human records in 2020 and
all 8,760 human records in 2017 have unknown measurement height.

Instrument coordinates in the device metadata are rounded to 51.8° N, 10.62° E.
The parser therefore uses the more precise dated station coordinates as an
explicit horizontal proxy, not a surveyed optical-sensor location accurate to
90 m. The 23 m instrument height does not identify a forest canopy. Historical
geography, raw device epochs and original metadata bytes are retained in
[station_metadata.json](station_metadata.json) and [metadata/](metadata/).

## Distinct observation endpoints

`y_low_visibility_qn3` is one when visibility is below 1,000 m, and zero when it
is at least 1,000 m, provided the visibility value is valid and QN is 3. This is
a low-visibility endpoint: rain, snow, aerosols and other causes are not assumed
to be cloud immersion. The QN10 column applies the same value rule with QN10
required instead.

`y_confirmed_fog_qn3` is a more selective fog proxy. A positive needs both
accepted visibility and weather QN, visibility below 1,000 m, and an explicit
native DWD current-local-fog code. A negative needs visibility at least 1,000 m
and an assigned, explicit nonfog and nonambiguous weather code. This second
endpoint consequently has much less complete support. It is not direct canopy
immersion truth. Again, the QN10 counterpart remains separate.

The native codebook was read directly from DWD, rather than inferred from NOAA
weather-code offsets. [weather_codebook.json](weather_codebook.json) retains
the code descriptions and source hash. Key handling is:

| Native DWD weather code | Use in the fog proxy |
|---|---|
| 42–49, 130, 132–135 | Current local fog, positive only with visibility below 1,000 m |
| 11, 12, 28, 40, 41, 120, 131 | Shallow, patchy, recent or distant fog; unknown |
| −1 | Weather not reported; unknown, including when visibility is high |
| −999, absent, invalid, reserved or unassigned codes | Unknown |
| Assigned nonfog/nonambiguous code with visibility at least 1,000 m | Negative |
| Assigned nonfog code with visibility below 1,000 m | Unknown for fog; positive for low visibility |

For example, native code 30 denotes a dust or sand storm; native code 130
denotes fog. Code 106 is unassigned. The 0–99 and 100–199 code blocks are
preserved as native code-block identifiers, not treated as a per-record
instrument/manual field. A fog code with high visibility is an unresolved
conflict, not a negative observation.

Cloud-layer measurements are retained as auxiliary raw fields only. Missing
cloud-base or cloud-layer data do not mean clear sky or zero cloud-base height.
No cloud-base value is converted to an absolute elevation, and no cloud-layer
field is used to supply a missing fog label.

## Actual source support

These counts describe source records and nullable labels, not model accuracy.
The denominators are complete UTC calendar years, including 29 February 2020.

| Source support | 2017, secondary only | 2020, primary |
|---|---:|---:|
| Calendar hours retained | 8,760 | 8,784 |
| Valid visibility hours | 8,760 | 8,356 |
| Absent visibility hours | 0 | 428 |
| Instrumental visibility, `I` | 0 | 7,627 |
| Human visibility, `P` | 8,760 | 729 |
| Visibility with supported instrument height | 0 | 7,625 |
| Weather source records | 8,760 | 7,792 |
| Weather assigned-code records | 5,867 | 4,169 |
| Weather explicitly not reported, code −1 | 2,893 | 3,623 |
| Cloud-layer source records | 8,760 | 8,540 |

All present visibility values in these years are valid nonnegative numbers;
there are no additional present-but-missing visibility records. Absent hours
are nevertheless kept in the output. Method, quality and weather support are
reported independently, not collapsed into a single complete-case count.

| QN3 label support | 2017 | 2020, all methods | 2020, supported instrument height |
|---|---:|---:|---:|
| Low-visibility labels known | 8,760 | 8,356 | 7,625 |
| Low visibility, positive | 4,522 | 3,568 | 3,050 |
| Low visibility, negative | 4,238 | 4,788 | 4,575 |
| Fog-proxy labels known | 3,405 | 3,116 | 2,843 |
| Fog proxy, positive | 2,665 | 2,436 | 2,179 |
| Fog proxy, negative | 740 | 680 | 664 |

Both QN10 endpoints have zero known labels in both years. That failure of the
original strict support requirement remains in the output and is not hidden by
the QN3 addendum. Full coverage tables are provided by [year](coverage_by_year.csv),
[month](coverage_by_month.csv), [UTC hour](coverage_by_utc_hour.csv), and
[height-support reason](coverage_by_height_reason.csv).

The full-year low-visibility record is useful for checking reporting coverage
and an explicitly registered external diagnostic. The fog-proxy subset is
strongly restricted by weather-report availability and its label definition.
Its observed positive fraction is not an unbiased annual immersion frequency.
One European summit and two source years also cannot establish global transfer,
1991–2020 climatological accuracy, forest-canopy water supply, or a cloud-base
trend.

## Reproduction and downstream contract

Run from the repository root:

```bash
python -m scripts.mci_dwd_visibility --download \
  --source-dir results/source/archives \
  --out results/source/normalized
python -m unittest tests.test_mci_dwd_visibility -v
```

`--out` is the normalization directory itself. The command writes
`hourly_observations.csv.gz`, the four coverage tables and `summary.json` inside
that directory. Without `--download`, only already cached archives are allowed.
An archive with a changed hash or size fails explicitly; no replacement URL,
new station, new year or newly published release is substituted.

The main table has **17,544 unique station/UTC-hour rows**. Its source station ID
is `00722`, normalized station ID `DWD_00722`, and region `Harz`. It includes
latitude/longitude, station and nullable measurement elevation, observation
method, source-presence flags, QN values, native raw weather and cloud fields,
height provenance, four explicit endpoint columns and their label reasons.
`elevation_m` is an alias for the supported measurement elevation, never an
automatic fallback to station ground height. Empty labels remain unknown.
There is no generic `y` column: a downstream protocol must choose an explicit
target and keep the full source support visible. There is no source-generated
day/night classification or sampling-slot field.

The committed [hourly source table](hourly_observations.csv.gz) has deterministic
gzip bytes and SHA256:

```text
a1791521e67fba270b2678f85b3d71008538af1c680c82e1d3ccd0f0383a2f44
```

An independent local replay produced byte-identical copies of all five table
outputs. [summary.json](summary.json) records `protocol_sha256`,
`source_manifest_sha256`, `qn3_addendum_sha256`, `source_parser_sha256`, archive
verification records, and each output's SHA256 in both `outputs[name].sha256`
and `output_sha256[name]`. This allows downstream sampling and evaluation to
link back to the exact normalized labels without incorporating this source
automatically into training.

The 11 source tests passed. They exercise missing versus negative labels,
native weather-code semantics, distinct QN policies, strict UTC timestamps,
duplicate and wrong-station rejection, leap-year calendar completion,
instrument-only dated heights, overlapping and absent epochs, pinned archive
integrity, and deterministic serialization with nullable labels.

**Attribution:** Datenquelle: Deutscher Wetterdienst (DWD), Climate Data Center,
CC BY 4.0. The normalized tables and source audit are derived from the pinned
archives. This audit is not a product release or a validation claim.
