# Independent airport terrain and satellite pilot — 2026-12-20

Stage 1a completed successfully (run 50599501052; artifact 17354324289). Airport-only 2024: 11 sites, 11,867 rows, 55 fog events.

| Model | Site MAE (pp) | Spearman | AUC | AP |
|---|---:|---:|---:|---:|
| training-fold constant | .568268 | -.902052 | .206411 | .003006 |
| MCI | .607098 | -.728931 | .424712 | .006361 |
| weather | .560812 | -.132119 | .925583 | .060047 |
| existing terrain | .269705 | .697041 | .948081 | .111523 |
| ridge/valley | .196067 | .838271 | .960111 | .162129 |

Day (7,868 rows/42 events, 11 airports): ridge/valley MAE .217336 pp, rho .954169. Early/night (3,999/13, 8 airports): MAE .281214, rho .215622. These are cross-validated development results, not independent mountain validation. The training-fold constant has an artificial inverse relation with the held-out site prevalence; its ranking and AUC are not meaningful reference discrimination.

Stage 1b/c launched (run 50600031953). Fixed hash selects half of the 2024 nominal airport UTC slots independent of outcome, split into 24 acquisition jobs. Calibrated Himawari HSD B07/B13/B15 sampled at site; estimate a contact proxy by matching apparent thermal temperature with modeled surface temperature and ERA5 low-cloud layer geometry. This is not a directly observed cloud bottom or proof of ground fog. Split nighttime/daytime thermal differences and exclude twilight. Existing raw ERA5 profile run 50555384117 used only as covariates. Actual acquisition support is audited.

S2 climatological allocation: independent 2019–2023 scenes, deterministic one per station-month from STAC, 5x5 20 m SCL patch contrasted with 144 systematic same-quarter-degree-cell samples; require at least 20 valid scenes. No use of 2024 labels; exclude cirrus, snow, unclassified and shadow. Local anomaly is a daytime cloud-cover correction, never a direct fog label. Use only same-date within-scene references; this pilot does not yet enforce full-cell mass preservation in a rendered probability map.

All model comparisons use identical matched station/time rows. Ablations: stage 1a ridge/valley, +vertical cloud geometry, +AHI, +S2, and integrated. Leave one airport out plus station-and-month exclusion sensitivity; report site MAE, rank, AUC/AP/log loss, paired site-bootstrap MAE change. Fail if common support <300 rows, <10 fog events, <3 positive sites or <6 total sites. Do not interpret success as a product upgrade. No mountain-truth files are downloaded; final evaluation remains locked. No frozen MCI product change.
