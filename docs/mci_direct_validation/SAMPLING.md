# Frozen external calendar sampling

Run date: 2026-12-14. This is observation preparation, not a model evaluation.

The frozen protocol is `config/mci_external_validation_protocol.json`, SHA256
`563ef8e3d9c95d0c6682b93a07fe5e39d4a56febb4e4819771a97042a656ff0a`.
The normalized input SHA256 is
`27c44b01494a27b5b16165b8d08679393925932d36a57b72120f79c5acaad509`.

```bash
python -m scripts.mci_external_sample \
  --scans results/mci_direct_validation/zeppelin_scan_observations.csv.gz \
  --protocol config/mci_external_validation_protocol.json \
  --out results/mci_direct_validation/sample
```

## Actual fixed-calendar support

The source contains 83,755 scans. The unchanged `kiri.mci.slots` function generates 384
nominal ERA5 times per year, or 1,536 times for 2015–2018. The CLI records every target
time in `sampling_coverage.csv`, including times outside the source release and times
without a scan within the allowed ±10 minutes. Only actual matched scans are written
to `observations.csv`.

| Year | Role | Full calendar | Within release | Matched | Known y | Positive y | Within-release unmatched |
|---|---|---:|---:|---:|---:|---:|---:|
| 2015 | Secondary | 384 | 32 | 0 | 0 | 0 | 32 |
| 2016 | Secondary | 384 | 384 | 167 | 167 | 52 | 217 |
| 2017 | Primary | 384 | 384 | 197 | 197 | 31 | 187 |
| 2018 | Secondary | 384 | 40 | 23 | 23 | 7 | 17 |
| Total | | 1,536 | 840 | 387 | 387 | 90 | 453 |

There are 696 outside-release target times. None is an observed clear-air case.
For 2015, no matched observations exist, even though the source has cloud scans in
that year. This remains an empty evaluation year; the calendar was not moved to
obtain observations.

All 387 selected source row IDs are unique. On this fixed sample, `y_strict` equals
`y` for every matched row. The three source yes-scans with maximum visibility at
or above 1 km were not selected by the fixed calendar. No alternate times were
searched to make the sensitivity differ.

## Matching and labels are separate

Matching reads scan midpoints, original source row IDs, release bounds and the
fixed time tolerance. It never ranks, filters, or substitutes scans by flag,
visibility, particle data or label availability. Equal-distance matches use the
earlier midpoint, then the lower source row ID. Duplicate source IDs and duplicate
midpoints are rejected. Integer timestamp searches explicitly use nanoseconds so
microsecond timestamps cannot silently become unmatched.

After matching, `y` retains the author's yes/no flag only when mean visibility is
finite and nonnegative, agrees with the source 1 km criterion, and scan duration
is 300–420 seconds. An inconsistent or unknown measurement stays unknown. The
strict sensitivity retains valid no-scans and requires the accepted yes-scan's
maximum visibility to be below 1 km. Missing or invalid maxima remain unknown.
FM120 positive bins are not labels.

`time` is the actual scan midpoint. `slot` is the nominal ERA5 time. The CSV keeps
all fields of the normalized scan input, including `source_row_id`, bounds, flag, visibility,
temperature and particle-availability summaries. Signed `offset_minutes` is
scan midpoint minus nominal slot. `is_day` uses solar elevation at the nominal
slot, consistent with the existing feature pipeline. Station position and height
come from the protocol: facility proxy 78.90715 N, 11.88668 E, GCVI inlet 480 m.

The source screening and incomplete instrument support described in [README.md](README.md)
remain limitations. These rows represent a single Arctic station's published
scan support, not a forest-immersion climatology or a full-year monitoring truth.

## Validation performed

`python -m unittest tests.test_mci_external_sample -v`: **10 tests passed**.
The tests cover outcome-independent nearest matching, earlier-time ties, inclusive
tolerance without rounding excess seconds, UTC-equivalent duplicate keys,
missing/invalid labels remaining unknown, strict-rule ambiguity, retention of
matched unknowns and normalized source fields, all 1,536 calendar slots, and the
frozen-protocol hash guard. The actual sampler subsequently completed successfully.

Output files under `results/mci_direct_validation/sample/`:

- `observations.csv`: 387 actual scans for feature extraction.
- `sampling_coverage.csv`: all 1,536 targets with explicit outside-release,
  unmatched, known and matched-unknown states.
- `sampling_by_year.csv`: the complete year-by-year support counts.
- `summary.json`: source/protocol/input/code hashes, source support, calendar hash,
  output hashes and method flags. No model score or release claim is generated.
