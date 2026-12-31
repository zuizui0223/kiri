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


## RF30b observations: no eligible new matched hourly record

18 high-elevation Japanese ISD stations inventoried. Sapporo/Kenashiyama and Hakodate/Yokotsudake were geographically novel enough to retrieve ISD files but lacked balanced valid visibility. Yahikoyama, Tsukubasan and Haigamine lacked a DEM cell within 750 m and 100 m elevation. Fujisan was within 30 km of a prior mountain station. The remaining 12 IDs were already in prior registries. JMA historical Fuji pages for 1995-07-15 and 2000-07-15 had a visibility column, but all 24 values were missing in both; the two Tsukuba probes had no visibility column. No valid new synchronized observation has been claimed.

## RF30c (run 52881814214): separate annual direct visibility benchmark

The same Tanzawa/Oyama publication states an annual mean fog frequency of 30% over 2009–2019 (annual range 24–38%; 2019 annual 35%, Sec 2.3.1). Use the GSI summit (35°26′27″ N, 139°13′52″ E; 1252 m), fixed strict matching and same prior mountain/camera exclusion. Check independent annual error on the *published annual v1.2 band*, not on the warm-season daytime band. For every model, update only 3 of 8 daily bins for six of twelve months: sum of three warm-hour predicted changes divided by 16, added to the stored annual band. This is a partial correction, approximately consistent with the product's equal-month / 3-hour sampling convention, not a new annual fit and not a direct match of all 24 hourly observations. Use the 30% benchmark and 35% single-year sensitivity; the one mountain cannot satisfy the primary >=3 matched visibility-region adoption rule. No observed annual values participate in fitting, the geometry selection, or the gate. ERA5 profiles are obtained using the original RF28 fixed sample. This separate evaluation is recorded in `annual_auxiliary_scores.csv` if the strict spatial match and ERA5 coverage pass.

[RF30c workflow](https://github.com/zuizui0223/kiri/actions/runs/52881814214).

**RF30c preparation outcome:** the published summit is independent of previous mountain stations (nearest 35.725 km) and camera slopes (167.754 km), but no released 500 m cell within 750 m satisfies the fixed 100 m elevation tolerance. It therefore has no valid product-matched support. The annual auxiliary observation is retained in the registry, **not scored**, and the weather stage is correctly skipped. Do not loosen the geometry validation to force a match; a separately labelled actual-elevation or slope-band validation with appropriately supported observations is needed.
