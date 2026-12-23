# Sentinel-2 cloud vs Himawari-9 cloud mask: mountain and lowland stations

Protocol: docs/S2_MOUNTAIN_PIXEL_CHECK_PLAN.md (fixed before computing).

|Class|Season|n|Stations|Agreement|κ|S2 only|Himawari only|S2 cloud|Himawari cloud|S2 snow|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|lowland|Apr-Nov|28705|181|0.77|0.52|2.0%|21.1%|53.6%|72.8%|0.1%|
|lowland|Dec-Mar|13638|181|0.77|0.54|0.9%|22.2%|50.1%|71.4%|5.1%|
|mountain|Apr-Nov|1784|10|0.83|0.65|2.7%|14.8%|52.2%|64.3%|1.6%|
|mountain|Dec-Mar|835|10|0.79|0.59|1.8%|19.4%|41.6%|59.2%|9.0%|

Mountain minus lowland 'S2 only' in Dec–Mar: +0.9 pp (flag threshold +5 pp): no flag
Run 51231762418, commit c6109c1d6c800ad6ccd5c2bf1aaaa249ac9397ad.
