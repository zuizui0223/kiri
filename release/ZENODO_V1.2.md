# Zenodo用の記入内容（slope cloud V1.2）
- Files: `slope-cloud-v1.2.zip`（GitHubのリリースと同じもの）
- Resource type: Dataset
- Title: kiri slope cloud V1.2: daytime low-cloud frequency on the mountain slopes of Japan (500 m and 100 m)
- Publication date: 2026-12-26
- Creators: （本人が記入。姓・名・所属・ORCID）
- License: Creative Commons Attribution 4.0 International
- Version: 1.2
- Language: English
- Keywords: cloud; mountain; Japan; Himawari; species distribution model; elevation; cloud frequency
- Related works: Is identical to — https://github.com/zuizui0223/kiri/releases/tag/slope-cloud-v1.2 (URL)
- Related works: Is documented by — https://github.com/zuizui0223/kiri/tree/slope-cloud-v1.2/docs (URL)

## Description
Maps of how often low cloud is seen in daytime over the mountain slopes of Japan, made from Himawari-8 and Himawari-9 images (August 2020 – November 2026; 08:00, 10:30, 12:00 and 15:00 JST). The 500 m product has 16 layers (May–October, seasons, hours, wind directions and others). A 100 m product estimates the 10:30 frequency in finer detail using terrain and Sentinel-2. "Equal-elevation difference" layers subtract the mean of the surrounding land at the same elevation, so that cloud and elevation can be separated in ecological analyses.

This is not a fog dataset: it does not tell whether a cloud touches the ground. The maps cover daytime only and are not climatological normals. Accuracy was tested at 10:30 only (the 100 m product in forest only). The effective detail of the 500 m product is about 2.5 km, and clouds may appear about 500 m too far north. See README.md for accuracy and limits, and keep the notices in ATTRIBUTION.md when reusing the data. Files are Cloud Optimized GeoTIFFs with Python and R examples.
