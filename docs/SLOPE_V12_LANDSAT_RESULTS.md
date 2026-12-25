# V1.2 independent sensor assessment

Run [51799699927](https://github.com/zuizui0223/kiri/actions/runs/51799699927). All 17 mountain regions scored. Forest only, geographic cross-fitting of Sentinel-2-derived wind coefficients; Landsat is evaluation-only. The published V1.1 uses a different, longer period and is a descriptive comparator.

| Arm | Elevation residual r | Local 2.5 km r | Local 5 km r |
|---|---:|---:|---:|
| matched baseline | .57325 | .24656 | .31375 |
| parallax | .59974 | .26426 | .35111 |
| wind | .64249 | .31403 | .43083 |
| both | .65155 | .32308 | .44689 |
| both + local | .65273 | .32796 | .44884 |
| published V1.1 | .62029 | .27785 | .32382 |

Both minus baseline: +.07830 [.05880,.10427], +.07652 [.03632,.11187], +.13315 [.09934,.16609] for the three metrics. Both minus V1.1: +.03126 [-.01907,.08149], +.04523 [.01075,.07412], +.12307 [.08181,.16371] (5 km wins 16/17). Four earlier holdout mountains: 5 km both minus V1.1 +.11280 [.01979,.17542] (4/4); 2.5 km +.01988 [-.05496,.06405] (3/4). Both+local minus both at 2.5 km +.00488 [-.00270,.01276] and at 5 km +.00195 [-.00187,.00608]. Do not adopt the further local-only model.

## Frozen season and year replication

Pre-specified before the new run: use the original baseline/parallax/wind/both algorithm, same geography, masks, ridge hyperparameter and held-out 2-degree groups. Refit coefficients in the new season using Sentinel-2 only; no Landsat calibration or model selection. May–October in 2024 and 2025, nominal 10:30 JST, using 9 existing monthly extraction artifacts and 3 new ones. New Landsat 8/9 red/SWIR observations from April–November 2024–2025 to estimate clear reflectance and May–October frequencies; unchanged classification, coverage, forest mask and aggregation criteria. Period-matched climatologies, not strictly same-day scene matches. Broad S2 training reference remains unchanged; Landsat is the independent response. Primary comparison: both versus matched baseline and published V1.1 at 2.5 and 5 km; report support losses explicitly. Four earlier holdouts supplementary. Require consistent improvement in matched period before extending across the full V1.1 record; no changes to published assets. Both+local retained only as diagnostic, not eligible for selection in this run.
