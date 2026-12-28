# kiri slope cloud V1.6 · Deposit metadata

Use the [original dataset ZIP](https://github.com/zuizui0223/kiri/releases/download/slope-cloud-v1.6/slope-cloud-v1.6.zip) for the data record. The source-code archives and the separate sensitivity analysis have different contents. Check for an existing record before creating a new one.

| Field | Value |
|---|---|
| Resource type | Dataset |
| Title | kiri slope cloud: daytime low-cloud frequency on the mountain slopes of Japan (500 m, 250 m and 100 m) |
| Creator | zuizui0223 |
| Version | 1.6 |
| Original publication date | 2026-12-28 |
| Rights | Creative Commons Attribution 4.0 International. Retain the third-party notices in ATTRIBUTION.md. |
| Keywords | Japan, mountain ecology, low cloud, Himawari-8, Himawari-9, GK2A, MODIS, remote sensing, species distribution modelling |
| Related release | https://github.com/zuizui0223/kiri/releases/tag/slope-cloud-v1.6 |
| File | slope-cloud-v1.6.zip (208300960 bytes) |
| SHA-256 | `4ecf6a68d6726acf3b130230fedb36b0af4d7e2539d14207110c18c773ab00c0` |

## Description

This dataset describes the frequency of visible daytime low clouds on mountain slopes in Japan. Himawari-8 and Himawari-9 observations cover August 2020 to November 2022 and August 2023 to November 2026. The 0.005° grid includes a May–October composite, seasonal summaries and time- and wind-specific layers. The 0.001° estimates use terrain, Sentinel-2 and Terra MODIS to represent finer-scale variation at 10:30 JST in May–October; the 0.0025° estimates do the same for the early afternoon (about 13:00 JST) with Aqua MODIS. A separate layer estimates the total low-cloud amount, including low cloud hidden under high cloud, from low-cloud amounts recorded by eye at Japanese weather stations (1973–2019) and elevation. Hourly layers from 08:00 to 15:00 come from the GK2A satellite (May–October, August 2023 to October 2026). All products include quality layers and differences from nearby locations at similar elevations. In version 1.3.2 the May–October layers and the 0.001° estimates combine Himawari with GK2A, and the hourly layers of version 1.3.1, which were wrong near coasts facing north to east and on high mountains with late snow, are corrected. The archive contains GeoTIFFs, validation tables, documentation, checksums and R and Python examples.

The data describe visible cloud cover. They do not establish ground contact, fog deposition or long-term climate normals. Grid spacing is distinct from effective spatial resolution. Landsat comparisons refer to 10:30 JST. In 12 forested mountain areas not used to build the product, correlations for local differences were 0.45 within about 5 km and 0.36 within about 2.5 km for the 500 m product; these areas informed the decision to combine the satellites. In 14 forested mountain areas never used before, correlations for local differences within about 2.5 km were 0.43 for the 100 m product against Landsat and 0.59 for the 250 m early-afternoon product against VIIRS (0.87 for both after correcting for noise in the reference). On land without trees, judged by the forested part of the same 500 m pixel in 30 areas, the mean offset was 0.0 percentage points (95% interval −0.3 to +0.3); large open areas without any forest and open land above 2,500 m could not be checked. The total low-cloud estimate had a mean error of 3.0 points at 75 weather stations not used for its formula and 2.1 points at 12 mountain stations (420–1,946 m) predicted with their region left out. The 12:00 and 15:00 layers were compared with VIIRS images at about 13:30 (May–October 2020–2026, 1,615 scenes); the mean correlation of differences at equal elevation was 0.79. The 08:00 and 10:30 layers from Himawari alone (version 1.3) were compared with same-day GK2A images under the same detection rule, with correlations of 0.92 and 0.89. Retain the source acknowledgements and redistribution conditions in ATTRIBUTION.md.
