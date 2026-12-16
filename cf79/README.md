# Cloud forest limits at 79 Neotropical locations
Source: Helmer et al. 2019, S3, https://doi.org/10.1371/journal.pone.0213155.s008 (CC0). The response is CFmin, not the cell elevation. A row is a location, not necessarily a distinct mountain.

The workflow at ba437f9 computes 1991–2020 profiles with 960 slots per month over 271 columns. It verifies all timestamps and counts before evaluation. Primary comparison uses all 79 observations. fixed36 was selected using a previous 48-slot pilot. It is exploratory and not a new test set. Spatial groups are connected components, linking sites within 50, 100 or 200 km. The base model is OLS on watershed maximum elevation, RH150 and region. H50 and Hpeak are based on a common 0–4000 m profile at 50 m steps. H50=0 may be censored. Positive gains indicate lower spatially held-out MAE in metres.

## Additional terrain comparison
After unpacking cf79-normal-results into output, run from repository root:

    python -m cf79.control output/results.csv terrain30.csv

lowest.csv holds the bilinearly interpolated average geopotential height of ERA5 model level 137 across 48 pilot slots (raw *_7_0.npy, zero-based level offset 10, g=9.80665). This proxy includes the coarse model terrain. It may itself help locate a boundary because coordinates were selected near the forest limit. Do not treat this prediction as an independent map of forest limits.

sensitivity48.csv uses only pilot data. To reconstruct with the Kiri_CFmin79.zip pilot archive unpacked at the repository root, create directory test and run python -m cf79.halves. A and B each use two slots per month, on different dates and UTC schedules between panels. They share the subset selection and forest observations. AB combines all 48. The results do not establish a climatic effect. Group gain weights spatial components equally and wins counts positive component mean gains.
