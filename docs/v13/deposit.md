# kiri slope cloud V2.2 · Deposit metadata

Use the [original dataset ZIP](https://github.com/zuizui0223/kiri/releases/download/slope-cloud-v2.2/slope-cloud-v2.2.zip) for the data record. The source-code archives have different contents. Check for an existing record before creating a new one.

| Field | Value |
|---|---|
| Resource type | Dataset |
| Title | kiri slope cloud: low-cloud frequency on the mountain slopes of Japan by day through the year and at night from May to October (500 m, 250 m and 100 m) |
| Creator | zuizui0223 |
| Version | 2.2 |
| Original publication date | 2026-12-29 |
| Rights | Creative Commons Attribution 4.0 International. Retain the third-party notices in ATTRIBUTION.md. |
| Keywords | Japan, Kyushu, mountain ecology, low cloud, night, winter, Himawari-8, Himawari-9, GK2A, MODIS, VIIRS, remote sensing, species distribution modelling |
| Related release | https://github.com/zuizui0223/kiri/releases/tag/slope-cloud-v2.2 |
| File | slope-cloud-v2.2.zip (540691058 bytes) |
| SHA-256 | `d88b9ada5e02d837e3f2f2daffb72a9d7496cbf0637a704995e487a07c619391` |

## Description

This dataset describes how often low cloud is seen from space over mountain slopes in Japan. Daytime layers (500 m) come from Himawari-8 and Himawari-9 (August 2020 to November 2022 and August 2023 to November 2026), combined with GK2A for May to October. They cover May to October and November to April, with monthly estimates. Night layers (about 01:40 JST, May to October 2023 to 2026) come from VIIRS. Finer estimates use terrain, Sentinel-2 and MODIS: 100 m at 10:30 JST and 250 m for the early afternoon in May to October for all Japan, and 100 m daytime means of both half-years. In summer some lowland tiles have no 100 m value; in winter most of Hokkaido, Tohoku and the Sea of Japan side have none because of snow. Estimates of the total amount add the low cloud hidden under high cloud, set by the low-cloud amounts that observers recorded at Japanese weather stations (1973 to 2019). All products include quality layers and differences from nearby places at similar elevations.

The data describe low cloud overhead. They do not establish ground contact, fog, fog deposition or long-term climate normals. On 13 mountains of Kyushu, cameras showed the summit inside the cloud in 64% of the cases classed as low cloud (95% interval 48 to 81%, 8 days in December 2026, preliminary). Grid spacing is distinct from effective spatial resolution.

Main checks: total amount against observers at 144 stations, each predicted without stations within 40 km, mean error 2.2 percentage points (May to October) and 2.2 at 88 stations (November to April); 3.1 at 76 stations at night. Local differences within about 2.5 km against Landsat in 14 mountain areas never used before, correlation 0.43 for the 100 m product (0.87 after correcting for noise in the reference); winter 100 m product of Kyushu in six areas kept aside, 0.87 against 0.62 for the 500 m product. Most weather stations are at low elevations, and no amount has been checked above 1,946 m. Retain the source acknowledgements and redistribution conditions in ATTRIBUTION.md.
