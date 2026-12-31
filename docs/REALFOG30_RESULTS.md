# RF30 — results from 2026-12-31; RF30b independent-data extension

## RF30 (run 52881121355)

Original released v1.2 archive verified; mode 1 cells agree bit-for-bit with v1.1 at 09/12/15. Nationwide method layer counts: method 1 = 342,820; 2 = 846; 3 = 822; 4 = 121. **All 1,789 changed cells plus 880 unchanged buffer cells are protected** (2,669 total). No output map is changed. Only five wholly unprotected mountain regions remain for the older-camera diagnostic.

Region-balanced MAE (percentage points; lower better):

| Panel | v1.2 | Elevation | IVT | Cloud-relative | IVT+cloud | Elevation+IVT+cloud |
|---|---:|---:|---:|---:|---:|---:|
| old LOMO (5 regions) | 10.417 | 7.184 | 6.226 | 6.824 | 6.722 | 8.071 |
| old fixed holdout (3 regions) | 9.048 | 4.913 | 8.367 | 5.698 | 9.026 | 5.748 |

Fixed panel by site:

| Site | v1.2 | Elevation | IVT | Cloud | IVT+cloud |
|---|---:|---:|---:|---:|---:|
| Tateyama | 4.983 | 5.792 | 4.588 | 2.198 | 4.918 |
| Hiuchi | 13.650 | 5.757 | 12.477 | 9.453 | 13.650 |
| Hiuchigatake | 8.510 | 3.191 | 8.036 | 5.442 | 8.510 |

The fixed combined physical gate essentially suppresses all correction at Hiuchi and Hiuchigatake, despite large errors. Dropping the gate reduces fixed physical MAE to 7.768 pp but still does not beat elevation alone (4.913). Gated cloud geometry shows a useful diagnostic signal at Tateyama, but this is neither a new site nor proof of improved transfer. IVT was helpful across the older five regions but not on the frozen 3-region panel. No causal attribution is warranted.

The original station-registry screen found no truly novel station under its strict 30 km exclusion from **any** previously included station. Therefore the primary new-data gate failed, **do not adopt**. External published Tanzawa visibility and camera observations registered separately, not substituted for matching hours.

## RF30b extension (run 52881451805)

A data-availability amendment was made after inspecting station identities, not their fog frequency. A previous lowland station within 30 km is not necessarily a previously observed mountain: keep exact source IDs/aliases excluded, require >=3 km from any prior station and >=30 km from any prior mountain station (>=600 m), still >=75 km from older cameras, unchanged spatial/elevation and temporal coverage checks. All alternative-model rules and pass criteria remain unchanged. Retain all retrieved screened reports even when their coverage fails. Explicitly probe JMA historical hourly visibility tables for Mt Fuji and Mt Tsukuba, including source URLs; no probe is treated as a valid long-term measurement. This is a separate expanded eligibility screen, not a retroactive success of RF30.

- [First completed Action](https://github.com/zuizui0223/kiri/actions/runs/52881121355)
- [RF30b extension](https://github.com/zuizui0223/kiri/actions/runs/52881451805)
- [Fixed plan](REALFOG30_PLAN.md)
