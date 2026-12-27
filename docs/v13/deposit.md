# kiri slope cloud V1.3.1 · Deposit metadata

> **登録はV1.3.2を待ってください。** V1.3.1の1時間ごとの層には誤りがあります（README.mdの訂正）。Wait for V1.3.2 before depositing: the hourly file of V1.3.1 contains an error.

Use the [original dataset ZIP](https://github.com/zuizui0223/kiri/releases/download/slope-cloud-v1.3.1/slope-cloud-v1.3.1.zip) for the data record. The source-code archives and the separate sensitivity analysis have different contents. Check for an existing record before creating a new one.

| Field | Value |
|---|---|
| Resource type | Dataset |
| Title | kiri slope cloud: daytime low-cloud frequency on the mountain slopes of Japan (500 m and 100 m) |
| Creator | zuizui0223 |
| Version | 1.3.1 |
| Original publication date | 2026-12-27 |
| Rights | Creative Commons Attribution 4.0 International. Retain the third-party notices in ATTRIBUTION.md. |
| Keywords | Japan, mountain ecology, low cloud, Himawari-8, Himawari-9, GK2A, remote sensing, species distribution modelling |
| Related release | https://github.com/zuizui0223/kiri/releases/tag/slope-cloud-v1.3.1 |
| File | slope-cloud-v1.3.1.zip (184274530 bytes) |
| SHA-256 | `28369ef40344e239b3617beefdce8fadcbf294f8a678a6b908f8525b2046fd32` |

## Description

This dataset describes the frequency of visible daytime low clouds on mountain slopes in Japan. Himawari-8 and Himawari-9 observations cover August 2020 to November 2022 and August 2023 to November 2026. The 0.005° grid includes a May–October composite, seasonal summaries and time- and wind-specific layers. The 0.001° estimates use terrain and Sentinel-2 to represent finer-scale variation at 10:30 JST in May–October. Hourly layers from 08:00 to 15:00 come from the GK2A satellite (May–October, August 2023 to October 2026). All products include quality layers and differences from nearby locations at similar elevations. Version 1.3.1 removes the stripes at about 2 km spacing that version 1.3 showed at 08:00 and 15:00, and adds the hourly layers. The archive contains GeoTIFFs, validation tables, documentation, checksums and R and Python examples.

The data describe visible cloud cover. They do not establish ground contact, fog deposition or long-term climate normals. Grid spacing is distinct from effective spatial resolution. Landsat comparisons refer to 10:30 JST. After release, 12 forested mountain areas never used in development gave correlations for local differences of 0.40 within about 5 km and 0.31 within about 2.5 km for the 500 m product, and 0.45 within about 2.5 km for the 100 m product. The 12:00 and 15:00 layers were compared with VIIRS cloud masks for 25 September to 30 November 2026. After release, the 08:00 and 10:30 layers were compared with same-day GK2A visible imagery (May–October, August 2023 to October 2026) under the same detection rule. Correlations of differences at equal elevation and illumination were 0.92 and 0.89. Retain the source acknowledgements and redistribution conditions in ATTRIBUTION.md.
