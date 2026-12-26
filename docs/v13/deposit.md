# kiri slope cloud V1.3 · Deposit metadata

Use the [original dataset ZIP](https://github.com/zuizui0223/kiri/releases/download/slope-cloud-v1.3/slope-cloud-v1.3.zip) for the data record. The source-code archives and the separate sensitivity analysis have different contents. Check for an existing record before creating a new one.

| Field | Value |
|---|---|
| Resource type | Dataset |
| Title | kiri slope cloud: daytime low-cloud frequency on the mountain slopes of Japan (500 m and 100 m) |
| Creator | zuizui0223 |
| Version | 1.3 |
| Original publication date | 2026-12-26 |
| Rights | Creative Commons Attribution 4.0 International. Retain the third-party notices in ATTRIBUTION.md. |
| Keywords | Japan, mountain ecology, low cloud, Himawari-8, Himawari-9, remote sensing, species distribution modelling |
| Related release | https://github.com/zuizui0223/kiri/releases/tag/slope-cloud-v1.3 |
| File | slope-cloud-v1.3.zip (153244772 bytes) |
| SHA-256 | `13c9ab029bb83dc77cae5e16190391744aae24b7561327fe452ce9db97996fc2` |

## Description

This dataset describes the frequency of visible daytime low clouds on mountain slopes in Japan. Himawari-8 and Himawari-9 observations cover August 2020 to November 2022 and August 2023 to November 2026. The 0.005° grid includes a May–October composite, seasonal summaries and time- and wind-specific layers. The 0.001° estimates use terrain and Sentinel-2 to represent finer-scale variation at 10:30 JST in May–October. Both products include quality layers and differences from nearby locations at similar elevations. Version 1.3 corrects image registration and cloud-height parallax, and removes the northward shift of about 500 m that remained at 10:30 JST in version 1.2. The archive contains GeoTIFFs, validation tables, documentation, checksums and R and Python examples.

The data describe visible cloud cover. They do not establish ground contact, fog deposition or long-term climate normals. Grid spacing is distinct from effective spatial resolution. Landsat comparisons in 17 forested mountain areas refer to 10:30 JST. The 12:00 and 15:00 layers were compared with VIIRS cloud masks for 25 September to 30 November 2026. After release, the 08:00 and 10:30 layers were compared with same-day GK2A visible imagery (May–October, August 2023 to October 2026) under the same detection rule. Correlations of differences at equal elevation and illumination were 0.92 and 0.89. Retain the source acknowledgements and redistribution conditions in ATTRIBUTION.md.
