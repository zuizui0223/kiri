# Calibrated MCI baseline on mountain truth panels (leave one site out)

Frozen MCI (code 0ece1c6, accumulation run 49945854061), annual cif at reported station height. Calibration logit(y) = a + b·logit(MCI) (+ country intercept where both JP and TW occur). Primary metric: absolute error at contact sites (≥ 300 m above the 5 km GLO-90 minimum). Units: panel A days per year, panels B and C percentage points.

## A_fog_days_1991_2020

Sites 10, contact 4, median lowest-level substitution share 0.79

|Model|MAE contact|MAE all|MAE basin|Spearman all|
|---|---:|---:|---:|---:|
|null|100.80|70.36|50.06|-1.00|
|elev_only|101.45|62.25|36.11|0.36|
|mci_cal|105.12|64.00|36.59|0.59|

|Site|Name|Group|Elev m|Contact|Observed|MCI raw|null|elev_only|mci_cal|
|---|---|---|---:|---|---:|---:|---:|---:|---:|
|47639|富士山|JP|3775|yes|209.08|8.40%|46.8|364.8|49.3|
|47821|阿蘇山|JP|1142|yes|188.80|13.28%|47.8|48.8|116.7|
|47622|軽井沢|JP|999||141.57|10.02%|50.3|45.0|75.3|
|47690|奥日光（日光）|JP|1292|yes|106.52|17.33%|52.4|60.7|234.0|
|47818|雲仙岳|JP|678|yes|98.62|7.03%|52.9|34.4|37.5|
|47637|飯田|JP|516||39.24|11.39%|58.8|33.9|117.3|
|47640|河口湖|JP|860||29.14|9.28%|60.6|48.5|78.6|
|47617|高山|JP|560||27.21|6.48%|61.0|37.5|37.3|
|47618|松本|JP|610||10.73|4.20%|66.8|44.7|16.9|
|47620|諏訪|JP|760||4.36|3.14%|72.5|55.5|13.9|

## B_hourly_fog_2016_2024

Sites 13, contact 6, median lowest-level substitution share 0.72

|Model|MAE contact|MAE all|MAE basin|Spearman all|
|---|---:|---:|---:|---:|
|null|3.35|2.00|0.84|-0.05|
|elev_only|4.30|2.41|0.78|0.32|
|mci_cal|3.61|2.11|0.82|0.46|
|mci_raw|6.11|6.39|6.62|0.62|

|Site|Name|Group|Elev m|Contact|Observed|MCI raw|null|elev_only|mci_cal|mci_raw|
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|
|TW467550|MOUNT MORRISON|TW|3850|yes|12.61|9.09%|4.04|30.78|3.67|9.09|
|TW467530|MOUNT ALISAN|TW|2406|yes|5.72|14.50%|6.10|5.99|8.91|14.50|
|47622099999|KARUIZAWA|JP|1005||3.90|10.19%|0.50|0.61|0.63|10.19|
|47690099999|NIKKO|JP|1294|yes|3.05|17.34%|0.51|0.74|0.75|17.34|
|TW467650|JOYUTANG|TW|1015|yes|2.84|7.50%|8.56|0.87|6.71|7.50|
|47818099999|UNZENDAKE|JP|680|yes|2.04|7.02%|0.54|0.51|0.56|7.02|
|47789099999|HIROSHIMA|JP|332|yes|1.93|1.48%|0.54|0.36|0.02|1.48|
|47640099999|KAWAGUCHIKO|JP|861||0.76|9.28%|0.60|0.67|0.77|9.28|
|47637099999|IIDA|JP|529||0.47|11.38%|0.63|0.53|1.00|11.38|
|47617099999|TAKAYAMA|JP|562||0.40|6.32%|0.64|0.56|0.63|6.32|
|47709099999|MATSUMOTO|JP|665||0.13|7.42%|0.73|0.69|0.80|7.42|
|47618099999|MATSUMOTO|JP|612||0.12|4.47%|0.73|0.67|0.59|4.47|
|47620099999|SUWA|JP|763||0.06|3.14%|0.79|0.81|0.62|3.14|

## C_rh98_2016_2024

Sites 14, contact 7, median lowest-level substitution share 0.56

|Model|MAE contact|MAE all|MAE basin|Spearman all|
|---|---:|---:|---:|---:|
|null|10.46|9.17|7.88|-0.29|
|elev_only|10.10|8.56|7.02|0.29|
|mci_cal|6.83|6.94|7.05|0.54|
|mci_raw|10.15|7.99|5.84|0.67|

|Site|Name|Group|Elev m|Contact|Observed|MCI raw|null|elev_only|mci_cal|mci_raw|
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|
|47622099999|KARUIZAWA|JP|1005||30.92|10.19%|6.21|6.20|9.28|10.19|
|TW467530|MOUNT ALISAN|TW|2406|yes|28.81|14.50%|18.30|18.10|29.59|14.50|
|TW467550|MOUNT MORRISON|TW|3850|yes|23.91|9.09%|20.26|49.37|17.81|9.09|
|47639099999|FUJISAN|JP|3778|yes|23.36|8.37%|6.44|26.07|8.09|8.37|
|47818099999|UNZENDAKE|JP|680|yes|21.54|7.02%|6.50|5.40|6.83|7.02|
|47690099999|NIKKO|JP|1294|yes|19.30|17.34%|6.58|7.58|18.21|17.34|
|TW467650|JOYUTANG|TW|1015|yes|13.76|7.50%|26.29|10.19|18.37|7.50|
|47640099999|KAWAGUCHIKO|JP|861||12.31|9.28%|6.92|6.41|9.78|9.28|
|47637099999|IIDA|JP|529||5.94|11.38%|7.45|5.81|13.90|11.38|
|47789099999|HIROSHIMA|JP|332|yes|5.65|1.48%|7.49|5.25|0.37|1.48|
|47617099999|TAKAYAMA|JP|562||5.51|6.32%|7.51|5.97|7.04|6.32|
|47709099999|MATSUMOTO|JP|665||1.76|7.42%|8.37|7.12|9.36|7.42|
|47618099999|MATSUMOTO|JP|612||1.36|4.47%|8.57|7.15|5.84|4.47|
|47620099999|SUWA|JP|763||1.05|3.14%|8.78|7.83|4.68|3.14|

Run 50598982167, commit 282204ed945d2e22e4ffef6b0bf094bd9d69c4b1.
