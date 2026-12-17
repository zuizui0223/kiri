# Which Romanian station reports fog? Historical replication

Across 2021–23 there were 4,724 discordant pair-hours including 188 low-only. All 452 stratified ERA5 comparisons had vertical support. AUC measures whether the difference in ERA5 cloud fraction between stations ranks high-only above low-only events.

| Pair | 2021 | 2022 | 2023 | Equal-year AUC | Equal-year balanced accuracy |
|---|---:|---:|---:|---:|---:|
| Cuntu–Tarcu | .663 | .726 | .628 | .672 | .647 |
| Predeal–Varfu Omu | .792 | .804 | .635 | .744 | .650 |

Only Cuntu 2022 and Predeal 2021 had date bootstrap 95% intervals entirely above .5. Restricting cross-direction comparisons to the same month and six-hour UTC band gave .710, .588, .559 at Cuntu and .676, .455, .250 at Predeal. The last two Predeal years had just 11 and 8 such comparisons, with low-only reports on only four and three dates in the primary sample. The 2023 Predeal both-code subset lacks both directions together and is omitted from scores.csv. See restricted.csv for overlap. These data suggest partial replication with seasonal confounding and sparse support. They do not validate 90 m resolution or long-term frequency.

## Concurrent station observations

With equal weights for years, the mean upper-minus-lower temperature was −3.58 °C for low-only vs −5.14 °C for matched high-only at Cuntu, and −5.12 vs −7.45 °C at Predeal. The difference remained positive in all six pair-years after removing each date or matching exact UTC hour. Only two of 188 low-only reports had the upper station warmer. Station differences cannot resolve thin inversions.

Upper winds were weaker by 2.41 and 6.40 m/s respectively in equal-year means. Cuntu 2022 changed sign on individual date deletions. Predeal 2023 contributes only three low-only reports. Neither wind nor temperature measurements constitute a test of causation.

## Reproduction

The two pairs were selected from the [2024 screen](../README.md). This is a historical test on the same stations. See [fixed design](design.md) and [acquisition run](https://github.com/zuizui0223/kiri/actions/runs/49947142426). Extract repeat-plan and all twelve repeat parts in this folder. Check inputs with `sha256sum -c inputs.sha256` and run `python weather.py` and `python score.py` using NumPy and pandas. Files come from scripts/romanian_repeat.py at 4e1c9269 using NOAA ISD Global Hourly and modified Copernicus ERA5 ARCO.

The same routine visibility and weather-code QC, position checks and 20 min pairing rules as 2024 apply. In each year and pair we take up to 48 high-only and 48 low-only UTC hours using a deterministic timestamp hash. The score is the upper minus lower fraction of cloud at reported elevation +2 m in a shared ERA5 profile. AUC assigns half credit to ties. Balanced accuracy uses a zero threshold with half credit for zero. Resample UTC dates 5,000 times per pair-year, retaining draws with both outcomes. Date percentiles describe observed-day variation only. Separate weather systems can span several dates. Codes requires available weather codes at both stations. Restricted ranks are exploratory and count only cross-direction comparisons within the same month or month and six-hour band. Comparison counts are dependent.

Weather comparisons use the full discordant inventory. QC-passing temperatures (°C) and wind speeds (m/s) are linked to each exact station, time and report type. Ambiguous duplicate keys are dropped for weather. For each low-only report the reference is the mean of all high-only reports from the same pair, year, month and UTC six-hour band. Controls may be reused. Differences are low-only minus reference. dt is upper minus lower temperature, inv indicates upper warmer, wl and wh are lower and upper wind speeds. day_delta equally weights low-only dates. weather_dates.csv re-matches after omitting each UTC date in turn. Exact hour and both-code subsets are sensitivity checks. Changing reporting coverage and simultaneous weather preclude causal attribution.
