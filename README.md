# Mountain fog truth inventory, Japan and Taiwan (step 0)

Rule fixed before any model comparison: mountain = elevation ≥ 500 m or ≥ 300 m above the GLO-90 minimum within 5 km. JMA usable = ≥ 5 clean annual fog-day values 1991–2020 (no mark or ')' only). ISD usable = ≥ 3 years 2016–2024 with ≥ 1000 valid-visibility station-hours and present weather on ≥ 50% of them (RH route: ≥ 2000 hours with temperature and dew point). Go if ≥ 10 usable sites.

## JMA annual fog days 1991–2020 (climatology backbone)

Official stations 158, with any clean value 156, mountain 12, **usable mountain 10** → GO; of these, rising ≥ 300 m above the 5 km minimum (slope/summit contact sites): 4

|Block|Name|Elev m|Rise 5 km m|Contact|Years|Span|Fog days/yr|
|---|---|---:|---:|---|---:|---|---:|
|47639|富士山|3775|2395|yes|13|1991–2003|209.1|
|47690|奥日光（日光）|1292|575|yes|25|1992–2019|106.5|
|47821|阿蘇山|1142|695|yes|20|1991–2014|188.8|
|47622|軽井沢|999|263||28|1991–2020|141.6|
|47640|河口湖|860|128||28|1992–2020|29.1|
|47620|諏訪|760|2||28|1992–2020|4.4|
|47818|雲仙岳|678|678|yes|26|1991–2019|98.6|
|47618|松本|610|58||26|1991–2020|10.7|
|47617|高山|560|40||29|1991–2020|27.2|
|47637|飯田|516|136||29|1991–2020|39.2|

## NOAA hourly 2016–2024, visibility + present weather, rule as fixed (Himawari era)

Candidates ≥ 250 m 18, mountain 11, **usable 0** (JP 0, TW 0) → NO-GO; contact sites 0

|ID|Name|Ctry|Elev m|Rise 5 km m|Contact|Years|Vis hours|Fog %|RH≥98 %|
|---|---|---|---:|---:|---|---:|---:|---:|---:|

## NOAA hourly 2016–2024, visibility + present weather, amendment A1 (weather coded on ≥ 50% of hours below 1 km) (Himawari era)

Candidates ≥ 250 m 18, mountain 11, **usable 10** (JP 10, TW 0) → GO; contact sites 3

|ID|Name|Ctry|Elev m|Rise 5 km m|Contact|Years|Vis hours|Fog %|RH≥98 %|
|---|---|---|---:|---:|---|---:|---:|---:|---:|
|47690099999|NIKKO|JA|1294|577|yes|9|72943|3.05|19.3|
|47622099999|KARUIZAWA|JA|1005|245||9|73029|3.90|30.9|
|47640099999|KAWAGUCHIKO|JA|861|164||9|72948|0.76|12.3|
|47620099999|SUWA|JA|763|4||9|73006|0.06|1.0|
|47818099999|UNZENDAKE|JA|680|617|yes|9|72084|2.04|21.5|
|47709099999|MATSUMOTO|JA|665|72||9|31263|0.13|1.8|
|47618099999|MATSUMOTO|JA|612|61||9|72586|0.12|1.4|
|47617099999|TAKAYAMA|JA|562|34||9|72973|0.40|5.5|
|47637099999|IIDA|JA|529|156||9|73045|0.47|5.9|
|47789099999|HIROSHIMA|JA|332|320|yes|9|55729|1.93|5.7|

## NOAA hourly 2016–2024, humidity (Himawari era)

Candidates ≥ 250 m 18, mountain 11, **usable 11** (JP 11, TW 0) → GO; contact sites 4

|ID|Name|Ctry|Elev m|Rise 5 km m|Contact|Years|Vis hours|Fog %|RH≥98 %|
|---|---|---|---:|---:|---|---:|---:|---:|---:|
|47639099999|FUJISAN|JA|3778|2299|yes|9|0|nan|23.4|
|47690099999|NIKKO|JA|1294|577|yes|9|72943|3.05|19.3|
|47622099999|KARUIZAWA|JA|1005|245||9|73029|3.90|30.9|
|47640099999|KAWAGUCHIKO|JA|861|164||9|72948|0.76|12.3|
|47620099999|SUWA|JA|763|4||9|73006|0.06|1.0|
|47818099999|UNZENDAKE|JA|680|617|yes|9|72084|2.04|21.5|
|47709099999|MATSUMOTO|JA|665|72||9|31263|0.13|1.8|
|47618099999|MATSUMOTO|JA|612|61||9|72586|0.12|1.4|
|47617099999|TAKAYAMA|JA|562|34||9|72973|0.40|5.5|
|47637099999|IIDA|JA|529|156||9|73045|0.47|5.9|
|47789099999|HIROSHIMA|JA|332|320|yes|9|55729|1.93|5.7|

## Taiwan CWA CODiS hourly 2016–2024 (Himawari era; fog = visibility < 1 km, RH ≥ 95 %, no rain)

Stations 3, **usable 3**, contact sites 3

|ID|Name|Elev m|Rise 5 km m|Contact|Years|Vis hours|Fog %|RH≥98 %|
|---|---|---:|---:|---|---:|---:|---:|---:|
|TW467550|MOUNT MORRISON|3850|2569|yes|9|22754|12.61|23.9|
|TW467530|MOUNT ALISAN|2406|1487|yes|9|22904|5.72|28.8|
|TW467650|JOYUTANG|1015|801|yes|9|22902|2.84|13.8|

Run 50597772655, commit e21bf10ef99b9957d357bbe5b566e5b074e290c2. Station coordinates are kept in workflow artifacts only.
