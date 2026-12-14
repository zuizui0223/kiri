# Independent direct-observation acquisition: Zeppelin

Audit date: 2026-12-14. This directory records source acquisition and interpretation only.
No MCI prediction was examined, fitted, scored, or used to choose a threshold in this acquisition.

## Outcome

The public Bolin Centre v1 archive was acquired and opened successfully. It contains actual
in situ optical cloud-particle measurements at a mountain observatory, together with visibility.
It is suitable for a **source-screened Arctic station transfer diagnostic** and for checking
particle evidence within published cloud scans. It is **not a tropical forest/canopy immersion
reference, an uninterrupted monitoring series, or a 1991–2020 frequency reference**.

The main scientific limit is observed directly in the data: every published `source_cloud_flag=no` scan has
missing FM120 particle data. Consequently, the particle series cannot supply independent
cloud/no-cloud labels on the whole observation support.

## Acquired source

Karlsson, L., Krejci, R., Koike, M., Ebell, K., and Zieger, P. (2021):
*Arctic cloud and aerosol measurements from Zeppelin Observatory, Svalbard, November 2015 to
February 2018*, version 1.0. DOI [10.17043/zeppelin-cloud-aerosol-1](https://doi.org/10.17043/zeppelin-cloud-aerosol-1).

- [Official metadata and download link](https://bolin.su.se/data/zeppelin-cloud-aerosol-1)
- [Published archive](https://bolin.su.se/data/uploads/karlsson-2021-1.zip)
- License: **CC BY 4.0**. Retain dataset attribution and identify processing changes.
- Companion primary article: [Karlsson et al. (2021), ACP 21, 8933–8959](https://acp.copernicus.org/articles/21/8933/2021/), DOI 10.5194/acp-21-8933-2021.
- Archive: 30,908,409 bytes; SHA256 `8d2e466cb20b289d7df8616dbf39f1cdea6bafa5356ae62fb0a26062956e6d99`.
- Audited data file: `zeppelin-cloud-aerosol-1_part1.nc4`, 24,432,175 bytes;
  SHA256 `094f68f71bd1da3f19c85a6cd883adb012c3206edc78c0dae7c56b86641d880a`.

The public archive also contains an aerosol-only part2 file and text headers for both files.
The source manifest records all hashes and acquisition responses.

## What the actual arrays contain

These counts are computed from the downloaded NetCDF, rather than from a catalogue description.

| Property | Actual result |
|---|---:|
| Published part1 scans | 83,755 |
| Distinct UTC dates with scan midpoints | 536 |
| First/last scan midpoint, UTC | 2015-11-27 08:23:25 / 2018-02-04 23:58:14 |
| Full interval bounds, UTC | 2015-11-27 08:20:13 to 2018-02-05 00:01:44 |
| Scan duration | 300–420 seconds |
| Sum of published scan duration | 8,651.35 hours |
| Published duration / full calendar interval | 45.02% |
| `cloud_flag=yes` / `cloud_flag=no` | 17,521 / 66,234 |
| Duration of yes / no scans | 1,699.52 / 6,951.83 hours |
| Finite mean / maximum visibility | 83,755 / 83,755 |
| Finite temperature | 81,255 |
| Rows with finite FM120 particle bins | 17,521, all `cloud_flag=yes` |
| Rows with one or more positive particle bins | 17,412 |
| Rows with valid bins all equal to zero | 109 |
| Rows with all particle bins missing | 66,234, all `cloud_flag=no` |
| `visibility_max < 1000 m`, scan duration ≥300 s | 17,518 |

All rows are ordered; their time intervals do not overlap. There is a 43-bin union of particle
diameter coordinates; each particle-observed row has 27 finite bins, and no row has all 43 bins
finite. Missing bins and missing rows remain missing. No negative particle values were found.
Do not sum `dN/dlogD` values as a number concentration without the appropriate bin widths and
instrument-bin mapping.

`visibility_mean < 1000 m` and `cloud_flag=yes` are identical for all 83,755 rows. This is a
sampling/control relationship, not evidence from two independent cloud instruments. Three yes
scans have maximum visibility at or above 1 km.

The published no-scans begin on **2016-04-14**. Before then, the distributed support is cloud-only.
The paper describes installation of the GCVI/whole-air switching valve in April 2017. The
earlier no-scan provenance is not resolved by the archive metadata. It must not be silently
described as a homogeneous, uninterrupted GCVI clear-air series. The monthly coverage table
retains both flags separately. Selection and missingness can bias any reported occurrence rate.

## Observation meaning and threshold

The source article defines station cloud using visibility below 1 km for at least five minutes.
GCVI operation follows visibility, with no precipitation exclusion. Source processing removes
mixed inlet-status scans, suspect instrumental/pollution intervals, and icing cases identified
with auxiliary observations and webcam checks. The reported 1,729 hours after screening need
not equal this distributed subset's 1,699.52 hours with published particle support.

The FM120 optically counts particles over approximately 3.5–46 μm bin-midpoint diameter.
Its south-facing probe can suffer size/wind sampling losses; ice and snow complicate cold-cloud
interpretation. It is about 5 m below the GCVI inlet. Cloudnet classifications describe a remote
column about 2 km away and must not become direct same-point labels.

These methodological statements refer to the article's sections 2.1–2.4 and 3.1. The normalized
CSV does **not** add a truth label. A later, separately frozen evaluation may use the published
source classification or a defined visibility endpoint, with a separate particle-concordance
analysis. A positive particle bin alone is not a source-defined cloud threshold.

The archived maximum visibility is the maximum of the source 1-second visibility readings
within each scan. Therefore, `max < 1000 m` over a scan of at least 300 seconds is a conservative
scan-summary approximation to the paper's duration criterion. The archive supplies no count of
valid 1-second readings, so uninterrupted 300-second validity cannot be independently established.
Do not call a scan-mean threshold exactly equivalent to the original one-second event rule.

## Location and height provenance

| Source | Position / height | Meaning and limitation |
|---|---|---|
| Bolin NetCDF global attributes | 78.9 N, 11.9 E | Rounded dataset metadata; inadequate to identify a 90 m pixel |
| Karlsson et al. (2021), §2.1 | 78°54′ N, 11°53′ E; 480 m a.s.l. | Rounded station coordinates; **GCVI inlet** height |
| Same article, §3.1 | FM120 about 5 m below GCVI | About 475 m a.s.l. is a difference-based estimate, not a surveyed optical-volume elevation |
| [EBAS/NILU official facility record](https://doi.nilu.no/doi/XDVZ-YJCJ) | 78.90715 N, 11.88668 E; 474 m | Current facility coordinates and ground/platform altitude, attached to a 2018–2026 trace-gas record; proxy for this study, not a historical optical-probe survey |
| [NASA AGAGE station page](https://www-air.larc.nasa.gov/missions/agage/stations/zeppelin) | 78.9072 N, 11.8867 E; 474 m | Corroborating facility coordinates in indexed official page; fetched HTML is a JavaScript shell. AGAGE's 15 m intake height is a different instrument and is not used here |

A provisional, explicitly approximate station extraction can use the EBAS facility position
without searching for the DSM pixel that improves model agreement. Keep the source inlet/optical
heights separate from terrain elevation. No 90 m optical-volume location has been established.

## Normalized fields

`zeppelin_scan_observations.csv.gz` retains one row per source scan:

- `time_utc`, `interval_start_utc`, `interval_end_utc`: ISO 8601 UTC, decoded from the source's
  independently defined time and time-bounds origins; timezone is explicit in both source variables.
- `source_row_id`: zero-based NetCDF row index; `source_cloud_flag`: unmodified `yes`/`no` inlet flag.
- `visibility_mean_m`, `visibility_max_m`: metres.
- `temperature_c`: source-adjusted sonic temperature in °C; source applied a −2.6°C adjustment.
- `wind_direction_deg`, `wind_speed_ms`, `updraft_velocity_ms`: source variables, degrees / m s⁻¹.
- `fm120_finite_bins`, `fm120_positive_bins`: transparent data-availability summaries, **not**
  concentrations or cloud labels. A zero positive-bin count with zero finite bins means unknown.
- `interval_duration_s`: support duration; never replaces an instrument uptime/status record.

The original NetCDF retains the full particle PSD, in `cm⁻³` for `dN/dlogD`, and bin midpoints in
metres. Raw source files remain unchanged. No missing interval is filled with clear conditions.

## Reproduction

From the repository root, with the dependencies listed in the script installed:

```bash
python -m scripts.mci_zeppelin --download
```

Or inspect an existing reviewed file without any request:

```bash
python -m scripts.mci_zeppelin \
  --source results/mci_direct_validation/zeppelin_bolin_data/zeppelin-cloud-aerosol-1_part1.nc4
```

The script pins the source hashes, uses the actual public download URL, preserves missingness,
checks scan ordering/support, writes normalized observations, raw NetCDF metadata and coverage
summaries, and never calls a model. Files are written under `results/mci_direct_validation/` by default.
The audited run used `h5netcdf==1.8.3` and `h5py==3.16.0`; these are the additional NetCDF4-reading
dependencies beyond the repository's existing requests/numpy/pandas/xarray stack. No existing
dependency file was changed by this acquisition.

`python -m unittest tests.test_mci_zeppelin` exercises independent clock origins, timezone/units,
unknown flag and missing-particle preservation, source flag independence from particle presence,
overlapping support rejection, and audited failure on access denial or a changed source hash.

## Other sources and access boundaries

The related [NIPR/ADS FM120 concentration dataset A20200309-001, version 2.00](https://ads.nipr.ac.jp/data/meta/A20200309-001/record)
would contain 10-minute concentrations over 2013–2019. Its official public API metadata was read
through the endpoint declared by the site's public application. The current record says
**Embargo**, data authority **limited**, open date **2030-03-31**, and required name/email entry.
No data request, login, credential use, alternative download route, or external contact was made.
Actual acquired concentration rows from that source: **0**.

The Luquillo ScienceBase item previously returned an explicit access block. It was not retried
and no proxy, CI route, or other credentials were used. Its forest-immersion time series remains
unacquired. Public ceilometer/cloud-base data are not substituted for same-point forest truth.

Valencia passive fog-water collection and Wayqecha weather/leaf-wetness experiments were checked
at their primary public metadata pages. They remain metadata-only leads here. A passive fog-water
zero or a leaf-wetness value must not be relabeled as direct cloud absence/presence without an
independently justified observation rule.

**Release implication:** source acquisition progressed; independent forest-immersion validation
and global 90 m product readiness are not established by this acquisition.
