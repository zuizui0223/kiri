# Daytime terrain and cloud layer intersection

The primary comparison is underpowered. No improvements are established and the product stays frozen. See [plan](LAYER_PLAN.md).

We screened NOAA ISD outside the 6,196 IDs in this experiment series, with a 10 km exclusion buffer. This is a series-specific exclusion. The screen covers available files ≥160 kB with nearby candidate stations and valid frozen MCI. It does not enumerate all mountain observatories worldwide. We chose 1974 by candidate counts from 16 years before scoring. The additional 2021 check is separate. No parameters were fitted.

The endpoint uses nonprecipitating daytime records with valid dewpoint depression, visibility <1 km and a fog code for positives. The matched comparison restricts observations to common reporting hours within each group (≥100 in ≥10 months). ERA5 profiles use 3 days per month at 3-hour intervals in the respective year, filtered by sun elevation. These profiles are not simultaneous matches to each station report. Frozen MCI remains the 1991–2020 reference.

At each site the terrain height is the reported elevation checked against GLO-30. We use 47 ERA5 model levels and interpolate the 0.2 cloud fraction crossings, keeping separate layers and truncating at the sampled top. The score is local fractional cloud cover inside the layer and zero outside. Terrain under the lowest model boundary (lowest height minus 10 m) also receives zero. This is a support failure and cannot be interpreted as cloud-free conditions. 'below' reports the fraction of all 288 profiles below which the station lies.

The layer model uses physical SD and SAT-ranked MCI with group mean preserved and bounds enforced. Direct uses the physical ordering. A positive scale factor preserves SAT ranks. Centered RMSE in percentage points is averaged equally across groups, with the flat MCI mean as reference. Spearman correlations require both observed and predicted variation. Aggregate correlations with different defined counts are not comparable.

## Common observation hours

No triple even by exhaustive distance check among 29 eligible mountain sites in 1974 or 4 in 2021. The table shows supplementary panels only. Rank columns are means on the same groups with all three ranks defined. Ten station IDs recur across years in the union of panels.

|Year and panel|Groups/sites|Flat RMSE|Layer RMSE|Direct RMSE|Rank groups|MCI rho|Layer rho|Direct rho|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|1974 mountain pairs 125 km|3/6|0.317|1.639|1.639|1|1|-1|-1|
|1974 mountain 250 km|1/3|0.582|0.582|0.582|0|NA|NA|NA|
|1974 incl. low sites 125 km|3/10|1.121|1.734|1.699|1|0.866|0|0.866|
|2021 incl. low sites 125 km|8/25|0.259|0.296|0.296|1|0|0.866|1|
|1974 incl. low sites 250 km|12/44|1.069|1.756|1.708|7|0.233|0.022|0.044|
|2021 incl. low sites 250 km|14/54|0.503|0.522|0.516|4|0.022|0.301|0.213|

All three stations of the 1974 mountain triple are below the model boundary throughout, explaining zero estimated SD. Among the three mountain pairs, the fully supported pair has no observed fog at either site, the second lacks support at both sites, and the third lacks support at one. No fully supported comparison of mountain ranks was possible. No panel of three or more had all stations above the model boundary throughout. Avoid interpreting missing vertical support as observed absence of fog.

[Full Actions run](https://github.com/zuizui0223/kiri/actions/runs/50591571726) and [replay](https://github.com/zuizui0223/kiri/actions/runs/50591662746). [Data](results/layer_data.csv), [group results](results/layer_scores.csv), [summary](results/layer_summary.csv). Run python layer_final.py with numpy, scipy and pandas at the repo root to verify all 420 rows. No production change.
