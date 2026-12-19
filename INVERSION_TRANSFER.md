# Shallow cloud persistence and inversion transfer

[ERA5 acquisition](https://github.com/zuizui0223/kiri/actions/runs/50553342511) · [Evaluation](https://github.com/zuizui0223/kiri/actions/runs/50553453304) · [Summary](results/inversion/summary.csv) · [Regional scores](results/inversion/scores.csv) · [Site features](results/inversion/main_sites.csv)

## Sample and definitions

The 36 sites and frozen daytime MCI are from CLOUD_DEPTH.md. The response is the 2023–24 morning fraction of reports with visibility below 1 km and fog coding, excluding recorded precipitation and missing dewpoint depression. No ERA5 data for those years enter the new features. Modified Copernicus ERA5 from ARCO model levels 88–137, NOAA ISD station reports. Sample one deterministic day per month in 2017–22 and 2025 at 07–11 UTC. Early drops 2025. This 84-day schedule differs from the previous optical schedule. It is a sparse transfer test. Only early is strictly forward in time.

For each bilinear corner at 09 UTC, interpolate cloud fraction at station elevation. Require at least 10% and a first crossing below 10% within 500 m. Interpolate the crossing height. Select the closest inversion base by absolute distance to that top among contiguous positive temperature gradients rising at least 0.2 K over 30 m or more with base between −100 and 1500 m relative to station. Capped is the frequency of qualifying shallow cases with an inversion. Near is exp(−absolute separation / 250 m). Rise and width are temperature increase and layer thickness. Near, rise and width are zero outside qualifying cases and averaged over all samples, retaining frequency information. No causal interpretation.

Hours counts consecutive shallow classifications including the center hour in the five samples, zero when absent. Duration in the site table divides hours by shallow frequency. 18.9% of weighted shallow cases occupy all five hours. Runs may extend beyond either window edge. These are window-limited measurements with no cloud tracking. Wind at station elevation plus 200 m locates a nearest grid column about 30 km upstream. Supply is upstream specific humidity in g/kg times positive wind projection toward the site, averaged over valid samples. Wet averages the same proxy with zero outside shallow conditions or unavailable profiles. This is a horizontal transport proxy, not moisture convergence.

## Models and decision

Within-range center station features and response. Train ridge regression with penalty 4 on four ranges after training-only scaling, predict deviations in the fifth. MCI and upper are untrained benchmarks. Base uses elevation and MCI. Shallow adds its occurrence. Inversion, duration and wind add their respective predictors to shallow. Full combines all, with noInv, noTime, noWind omitting one block each. External excludes the Alps only from reporting. Humid changes the outcome to humid low visibility. Group means weight ranges equally.

Main RMSE is 8.131 percentage points and mean Spearman .237 for full versus 6.775 and .410 for MCI. Only the Carpathians improve both, and there the rank advantage disappears in early. Early overall gives 8.146 and .224. Do not promote the correction to beta. Five reused regions and sparse shallow cases limit generalization.

## Replay

Use the cap-results artifact, put cap_events.csv.gz at repository root and run python cap_eval.py with numpy, pandas and scipy. Alternatively extract the 14 input artifacts under profiles/ and omit the cached CSV. For a new acquisition run cap_fetch.py with indices 0 through 13 using xarray, zarr and gcsfs and update the upstream run ID in cap-analysis.yml. The committed CSVs retain the principal outputs after artifact expiry.
