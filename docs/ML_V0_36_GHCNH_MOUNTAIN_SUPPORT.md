# V0.36: the frozen 2025 mountain test fails its metadata support gate

## Decision

The successor archive resolves the obsolete ISD full-year inventory problem,
but the frozen independent mountain design still cannot proceed. The current
strict legacy-to-GHCNh crosswalk yields **14 unexposed high-elevation sites in
4 zones**, below **30 sites in 5 zones**. No independent 2025 model predictions
were evaluated, and no new station observation files were read for this plan.

The selection preserves the V0.30 2025 year, 192 nominal sampling slots,
3,284 excluded station IDs, 2,048 excluded two-degree blocks, one-per-block
rule, altitude-priority hash order and regional caps. It additionally excludes
2,805 potentially reused GHCN aliases through geometry or original WMO/ICAO
identifiers. Ambiguous forward and reverse station matches are rejected.

Only archive eligibility changes: an old ISD END date extending through
December 2025 is no longer required, because that archive stopped earlier.
Instead, a station must have a unique strict successor match and a 2025
GHCNh file. File presence does not establish annual observation coverage.

## Executed metadata result

The official 2025 listing contains 13,158 files in 14 pages. Every original
XML listing page, the source metadata, hashes and crosswalk are archived.

| Sequential stage | All sites | At least 1,500 m | High-elevation zones |
|---|---:|---:|---:|
| Legacy history overlapping 1 January 2025 | 12,716 | 650 | 24 |
| Unique strict geographic match | 8,185 | 464 | 23 |
| One-to-one successor identity | 8,139 | 464 | 23 |
| Successor 2025 file present | 7,980 | 460 | 23 |
| Remove prior GHCN aliases and old IDs | 6,051 | 265 | 12 |
| Remove prior 2-degree blocks | 2,013 | 18 | 4 |
| Outside the original regional domain | 2,013 | 18 | 4 |
| One-per-block and frozen zone caps | **188** | **14** | **4** |

The complete planned panel has 24 zones and altitude counts of 14 high,
56 middle and 118 low sites. The mountain shortfall is principally caused by
prior spatial exposure. Before final one-per-block selection there are already
only 18 high candidates in 4 zones, so changing the caps would not resolve it.
These counts apply to this verified crosswalk frame; they are not a claim that
the world's complete GHCNh network has only 14 usable mountain stations.

A separate metadata-only census checked whether removing the dependence on
an old ISD crosswalk could resolve the shortage while retaining all geographic
exclusions. The complete successor frame has 31 high-elevation metadata rows
in 21 distinct two-degree blocks across six zones. Requiring a globally unique
valid WMO or ICAO identifier leaves 29 rows, still in 21 blocks and six zones.
One-per-block selection and the existing regional caps therefore have a
ceiling of **21 high sites in six zones**, before observing any temporal
coverage. This also fails the 30-site requirement. No replacement plan was
selected and no outcome was read. The prospective native-frame identity
protocol would need its own specification if this route were ever pursued.
Counts and exact filters are retained in
`docs/evidence/ML_V0_36_native_frame_feasibility.json`.

The metadata gate is false. Actual reference coverage, positive-site support,
weather support and model skill remain untested for the 188 candidates.
Do not reinterpret the low-elevation panel as a successful mountain test or
weaken the geographic exclusions in response to this result.

## Remaining frozen gates

If an independently justified extension of the observation frame is later
specified, it must still provide at least 30 sites at >=1,500 m, at least 5
zones and 5 positive sites, >=80% retrieval, >=70% known reference night hours,
and >=10 months each with >=50% known coverage. Reference hours exclude the
48 sparse sampling dates. Frozen models and >=80% weather coverage remain.

Existing source-network stations can support a separately specified temporal
transfer experiment, but cannot be relabeled as this spatially independent
mountain test. No alternative year or study design is substituted here.

## ERA5 route verified without retrieving meteorological arrays

On 2026-12-14 JST, both unchanged ARCO ERA5 stores were verified through live
metadata and small coordinate reads:

- `gs://gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1`
- `gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3`

Both advertise stable ERA5 through 2026-08-31. All six required model fields,
five surface fields, the shared 0.25-degree grid and levels 120-137 are present.
The first and last scheduled 2025 time coordinates were decoded. All 34 HEAD
checks of the corresponding model/surface objects returned HTTP 200 with
positive content lengths. Thus the currently identified barrier is the
independent mountain observation frame, not absent 2025 weather predictors.
Finite values at every planned station/time would still require the ordinary
weather retrieval and coverage checks if the observation gate ever passes.

Primary source: [ARCO ERA5 maintainer documentation](https://github.com/google-research/arco-era5).
Metadata SHA256 values were
`d80aabbf305a97acda10d48eea5eaefb23e6feb0f1c2c06282fc2006e152ce58`
(model) and `120af9ce5ff1c78258ad3cdaa60b8469ab9bc38b5a9c27ad13824c71441af39f`
(surface). Availability is determined from valid_time_stop and actual objects,
not from the allocated Zarr array shape.

## Implementation and checks

`physics_ml_ghcnh_mountain_plan.py` reads only station metadata and object
listings. Seven tests cover metadata ambiguity, exact tolerance and dateline
matching, previous identifiers/blocks, alias exclusion and deterministic
altitude-first selection. The workflow archives the metadata result and has
no downstream observation acquisition or model-evaluation job.

## Completed CI metadata run

[Run 49179744598](https://github.com/zuizui0223/kiri/actions/runs/49179744598)
completed successfully on commit `d0790c49ae48df7560319988e23823897827c284`.
All seven planner tests passed. The runner reproduced 188 planned sites,
14 high sites, four high zones and `metadata_gate=false`. The workflow's
successful execution means the negative support result was recorded correctly;
it does not mean the scientific support gate passed. Artifact
`ghcnh-mountain-plan-v036` (ID 16704115688, 2,938,092 bytes) preserves the full
crosswalk, selected plan, exclusions and raw metadata/listing pages. ZIP SHA256:
`bdef4c48e14b284dc406b044af9c3abdbcd79fbf062b65797e50a908acca5ab3`.
