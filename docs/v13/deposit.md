# kiri slope cloud V1.3.2 · Deposit metadata

Use the [original dataset ZIP](https://github.com/zuizui0223/kiri/releases/download/slope-cloud-v1.3.2/slope-cloud-v1.3.2.zip) for the data record. The source-code archives and the separate sensitivity analysis have different contents. Check for an existing record before creating a new one.

| Field | Value |
|---|---|
| Resource type | Dataset |
| Title | kiri slope cloud: daytime low-cloud frequency on the mountain slopes of Japan (500 m and 100 m) |
| Creator | zuizui0223 |
| Version | 1.3.2 |
| Original publication date | 2026-12-27 |
| Rights | Creative Commons Attribution 4.0 International. Retain the third-party notices in ATTRIBUTION.md. |
| Keywords | Japan, mountain ecology, low cloud, Himawari-8, Himawari-9, GK2A, remote sensing, species distribution modelling |
| Related release | https://github.com/zuizui0223/kiri/releases/tag/slope-cloud-v1.3.2 |
| File | slope-cloud-v1.3.2.zip (182696516 bytes) |
| SHA-256 | `f00d69a51a71158d85571d167494bee8cc85a1f04a6d8ce79f68071a9848eedf` |

## Description

This dataset describes the frequency of visible daytime low clouds on mountain slopes in Japan. Himawari-8 and Himawari-9 observations cover August 2020 to November 2022 and August 2023 to November 2026. The 0.005° grid includes a May–October composite, seasonal summaries and time- and wind-specific layers. The 0.001° estimates use terrain and Sentinel-2 to represent finer-scale variation at 10:30 JST in May–October. Hourly layers from 08:00 to 15:00 come from the GK2A satellite (May–October, August 2023 to October 2026). All products include quality layers and differences from nearby locations at similar elevations. In version 1.3.2 the May–October layers and the 0.001° estimates combine Himawari with GK2A, and the hourly layers of version 1.3.1, which were wrong near coasts facing north to east and on high mountains with late snow, are corrected. The archive contains GeoTIFFs, validation tables, documentation, checksums and R and Python examples.

The data describe visible cloud cover. They do not establish ground contact, fog deposition or long-term climate normals. Grid spacing is distinct from effective spatial resolution. Landsat comparisons refer to 10:30 JST. In 12 forested mountain areas not used to build the product, correlations for local differences were 0.45 within about 5 km and 0.36 within about 2.5 km for the 500 m product; these areas informed the decision to combine the satellites. The 100 m product gave 0.465 within about 2.5 km in 16 areas not used for training. The 12:00 and 15:00 layers were compared with VIIRS images at about 13:30 (May–October 2020–2026, 1,615 scenes); the mean correlation of differences at equal elevation was 0.79. The 08:00 and 10:30 layers from Himawari alone (version 1.3) were compared with same-day GK2A images under the same detection rule, with correlations of 0.92 and 0.89. Retain the source acknowledgements and redistribution conditions in ATTRIBUTION.md.
