# Sentinel-2 cloud frequency (20 m): ground validation

Protocol: docs/S2_GROUND_VALIDATION_PLAN.md (fixed before running). Cloud = SCL 8/9 at the station pixel; ground cloudy = ISD coverage code ≥ 07 (BKN, OVC) or 09 (obscured) in the nearest report within ±30 min.

Stations with scenes 230; scene–report pairs with a valid pixel 119860 at 230 stations; median |Δt| 13 min.

## Per scene

|Target|n|Ground cloudy %|Satellite cloud %|Hit rate|False alarm|Accuracy|κ|
|---|---:|---:|---:|---:|---:|---:|---:|
|total cover, pixel|44279|61.9|53.8|0.80|0.08|0.83|0.65|
|total cover, 3×3 majority|44279|61.9|53.7|0.79|0.08|0.83|0.65|
|cloud base ≤ 3000 m, pixel|42488|40.5|54.8|0.87|0.36|0.75|0.52|

Spearman between 1 km cloud fraction and total cover code: 0.72.

|Season|n|Ground cloudy %|Satellite cloud %|Hit rate|False alarm|κ|
|---|---:|---:|---:|---:|---:|---:|
|DJF|10231|55.5|46.6|0.77|0.09|0.67|
|JJA|13269|67.4|58.8|0.80|0.08|0.61|
|MAM|10792|64.0|56.7|0.82|0.08|0.66|
|SON|9987|58.8|51.4|0.79|0.09|0.65|

## Per station (≥ 50 matched scenes, same scenes for both)

Stations 91; mean absolute difference 10.3 pp; mean bias -7.0 pp (satellite − ground); Spearman across stations 0.69; satellite mean 53.3 %, ground mean 60.3 %.

## Stations ≥ 250 m: ground fog or saturation vs pixel cloud

Stations 18.

|Target|n|Ground %|Satellite cloud %|Hit rate|False alarm|κ|
|---|---:|---:|---:|---:|---:|---:|
|fog (vis < 1 km, fog code)|9182|0.4|51.5|0.97|0.99|0.01|
|RH ≥ 98 %|9692|4.4|51.4|0.97|0.92|0.08|

Run 50675814891, commit cbbf09d5bb51ac2f91046a0bb29c4139d1a87a06.
