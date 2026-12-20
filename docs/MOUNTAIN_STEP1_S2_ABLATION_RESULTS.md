# Independent S2-only ablation (run 50600289099)

All 11 airport shards succeeded: 480/528 selected historical scenes (40–47 per airport), 90.9% valid. Source is 2019–2023 S2 (available scenes, excluding 2024), with paired within-scene reference. No mountain truth. Compare common illumination-valid 2024 airport rows (10,494, 49 fog events, 11 sites). S2 climatological cloud cover anomalies range -0.0471 to +0.0678.

| Split | Panel | Ridge MAE pp | +S2 MAE pp | Ridge rho | +S2 rho | Ridge AP | +S2 AP |
|---|---|---:|---:|---:|---:|---:|---:|
| station | all | .215109 | .273857 | .806380 | .801824 | .164074 | .136400 |
| station | day | .219220 | .291933 | .935819 | .871596 | .191058 | .158537 |
| station+month | all | .246737 | .300718 | .806380 | .783601 | .154855 | .133079 |
| station+month | day | .239816 | .307512 | .908295 | .889946 | .182358 | .157614 |

Day station+month: baseline minus S2 MAE = -.067695 pp (station bootstrap 95% interval -.148491,-.001184). Overall station+month -.053981[-.136338,.014589]. S2 climatological anomalies do not improve the predeclared airport model. Do not adopt static S2 correction on its own. Same-site night control does not rescue overall MAE. These are retrospective development scores; night has only seven fog events.

Interpretation: S2 cloud-cover anomaly cannot be identified with ground-contact fog; the negative result does not rule out a same-time, low-cloud/contact-gated spatial allocation, which is being evaluated by the already-running integrated comparison (50600031953), but that integration still uses historical S2 anomaly, not simultaneous S2. Do not adjust it based on this result before scoring; keep locked mountain truth unused. No product change.
