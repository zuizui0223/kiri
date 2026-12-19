# Landsat cloud boundaries and slope exposure

Exploratory analysis of 27 stations in four previously studied regions. [Data preparation](slope_data.py) and [comparison](slope_test.py) use the archived Landsat QA patches, ERA5 contact weights and [evaluation inputs](results/cv_inputs.csv). No parameters fitted to station responses.

Within each 11×11 reference lattice (spacing 1/44 degree), use adjacent horizontal or vertical pairs with ≥50 m relief, lower patch <50% cloudy and higher patch ≥50% cloudy. Each patch needs five valid pixels of nine. Take median midpoint elevation with ≥3 pairs. This is a proxy for a cloud margin and can also reflect overlying clouds. The sampling interval limits horizontal localization even with 30 m Copernicus DEM.

Project the DEM gradient from ±300 m offsets onto nearest-grid ERA5 10 m wind at the archived hour. Split edges by mean projected gradient beyond ±0.01 at speed ≥1 m/s, requiring ≥2 pairs per side. Use the corresponding median on each slope, pooled median on neutral terrain or if splitting fails. Compare with a 90° rotation. Multiply cloud fraction by logistic((elevation − median)/150 m), then take station minus reference mean. Keep original thermal contrast where the pooled threshold fails. Retain original ERA5 weights and five-scene prior. Edge counts can include shared endpoints. The wind represents regional flow and may miss local channeling.

Compare centered RMSE (percentage points), Spearman averaged equally across regions, and pooled pair counts. Main uses morning fog observations in 2023–24. Outside excludes those years from imagery. Each annual analysis omits its own imagery year. Reused years and stations do not represent independent replications.

## Diagnostics

Of 432 usable site-dates with positive ERA5 weight, 293 supported pooled boundaries (61.0% of total weight), 208 supported both sides (40.6%). The median windward minus lee proxy was −6.9 m against median vertical bracketing of 182 m. Station elevation and the DEM differed by a median absolute 107 m and maximum 1012 m. Exposure assigned at the registered coordinates is particularly uncertain.

Additional exploratory controls after the initial run retain the identical pooled availability rule. Static uses median reference DEM instead of changing cloud margins. Terrain also makes cloud fraction spatially uniform at the scene reference mean. Mask uses the optical contrast alone on eligible dates. DEM substitutes DEM height at the target in the pooled score. Aligned retains original thermal contrast when absolute DEM mismatch exceeds 150 m. These controls still use satellite selection and ERA5 weights.

## Decision

Keep beta unchanged. Slope exposure improved both averages over MCI but lost to pooling on RMSE in all eight annual tests and never changed their average ranks. The pooled gain was concentrated in the Balkans and Sudetes. Using DEM height at target shrank the apparent advantage, and restricting changes to better aligned sites reversed the RMSE gain. Check station coordinates before further tuning.

[Inputs](https://github.com/zuizui0223/kiri/actions/runs/50553341346) · [First run](https://github.com/zuizui0223/kiri/actions/runs/50553445594) · [Complete controls and event artifacts](https://github.com/zuizui0223/kiri/actions/runs/50553511470) · [Station predictions in fractions](results/slope_predictions.csv). Join on key and period to results/cv_inputs.csv for target y and base. Raw replay depends on unexpired Actions artifacts.

## Results

```
base period        area      rmse      rho  correct  pairs
  main     Balkans  5.221994 0.600000      7.0     10
  main Carpathians  8.862435 0.285714     18.0     28
  main        Harz  3.195503 0.314286      9.0     15
  main     Sudetes 11.139963 0.452381     18.0     28
             rmse       rho  correct  pairs
period                                     
2017     7.092631  0.416667     53.0     81
2018     6.810826  0.497619     54.0     81
2019     6.992086  0.271429     50.0     81
2020     6.930532  0.451190     50.0     76
2021     7.270417  0.371429     52.0     81
2022     5.971838  0.415476     50.0     76
2023     7.580705  0.326190     51.0     81
2024     6.851706  0.373810     51.0     81
humid    7.119133  0.282143     49.0     81
main     7.104974  0.413095     52.0     81
outside  7.104974  0.413095     52.0     81
full period        area      rmse       rho  correct  pairs
  main     Balkans  4.851126  0.900000      9.0     10
  main Carpathians  9.275490 -0.119048     14.0     28
  main        Harz  3.173410  0.314286      9.0     15
  main     Sudetes 10.782026  0.523810     19.0     28
             rmse       rho  correct  pairs
period                                     
2017     7.031767  0.333333     50.0     81
2018     6.698904  0.439286     52.0     81
2019     6.892326  0.330952     49.0     81
2020     6.829725  0.470238     50.0     76
2021     7.185411  0.322619     50.0     81
2022     5.914580  0.276190     46.0     76
2023     7.484137  0.445238     53.0     81
2024     6.826970  0.401190     51.0     81
humid    6.960871  0.316667     48.0     81
main     7.020513  0.404762     51.0     81
outside  7.044763  0.446429     52.0     81
pool period        area      rmse      rho  correct  pairs
  main     Balkans  3.915828 0.900000      9.0     10
  main Carpathians  9.392194 0.119048     16.0     28
  main        Harz  3.222718 0.314286      9.0     15
  main     Sudetes 10.443411 0.523810     19.0     28
             rmse       rho  correct  pairs
period                                     
2017     6.781012  0.404762     53.0     81
2018     6.453244  0.492857     54.0     81
2019     6.651856  0.378571     51.0     81
2020     6.607451  0.526190     52.0     76
2021     6.986221  0.365476     51.0     81
2022     5.675217  0.389286     50.0     76
2023     7.215153  0.445238     53.0     81
2024     6.601784  0.426190     52.0     81
humid    6.707214  0.405952     52.0     81
main     6.743538  0.464286     53.0     81
outside  6.799479  0.458333     53.0     81
slope period        area      rmse      rho  correct  pairs
  main     Balkans  3.953272 0.900000      9.0     10
  main Carpathians  9.402064 0.119048     16.0     28
  main        Harz  3.238443 0.314286      9.0     15
  main     Sudetes 10.477401 0.523810     19.0     28
             rmse       rho  correct  pairs
period                                     
2017     6.806156  0.404762     53.0     81
2018     6.477997  0.492857     54.0     81
2019     6.674163  0.378571     51.0     81
2020     6.628384  0.526190     52.0     76
2021     6.998258  0.365476     51.0     81
2022     5.696890  0.389286     50.0     76
2023     7.238014  0.445238     53.0     81
2024     6.621613  0.426190     52.0     81
humid    6.731282  0.405952     52.0     81
main     6.767795  0.464286     53.0     81
outside  6.819048  0.458333     53.0     81
rotated period        area      rmse      rho  correct  pairs
  main     Balkans  3.920779 0.900000      9.0     10
  main Carpathians  9.404592 0.119048     16.0     28
  main        Harz  3.245612 0.314286      9.0     15
  main     Sudetes 10.452604 0.523810     19.0     28
             rmse       rho  correct  pairs
period                                     
2017     6.785245  0.404762     53.0     81
2018     6.461104  0.492857     54.0     81
2019     6.659356  0.378571     51.0     81
2020     6.615740  0.526190     52.0     76
2021     6.993154  0.365476     51.0     81
2022     5.675605  0.389286     50.0     76
2023     7.228024  0.475000     54.0     81
2024     6.613157  0.426190     52.0     81
humid    6.717905  0.405952     52.0     81
main     6.755897  0.464286     53.0     81
outside  6.812961  0.483333     54.0     81
static period        area      rmse      rho  correct  pairs
  main     Balkans  4.158934 0.900000      9.0     10
  main Carpathians  9.365467 0.238095     17.0     28
  main        Harz  3.234854 0.314286      9.0     15
  main     Sudetes 10.526032 0.523810     19.0     28
             rmse       rho  correct  pairs
period                                     
2017     6.841269  0.404762     53.0     81
2018     6.516185  0.510714     55.0     81
2019     6.714323  0.408333     52.0     81
2020     6.664174  0.555952     53.0     76
2021     7.037725  0.365476     51.0     81
2022     5.731888  0.389286     50.0     76
2023     7.296320  0.475000     54.0     81
2024     6.669043  0.401190     51.0     81
humid    6.787076  0.429762     53.0     81
main     6.821322  0.494048     54.0     81
outside  6.880514  0.458333     53.0     81
mask period        area      rmse       rho  correct  pairs
  main     Balkans  4.860833  0.900000      9.0     10
  main Carpathians  9.297407 -0.047619     15.0     28
  main        Harz  3.212881  0.314286      9.0     15
  main     Sudetes 10.737256  0.523810     19.0     28
             rmse       rho  correct  pairs
period                                     
2017     7.031713  0.339286     51.0     81
2018     6.705714  0.457143     53.0     81
2019     6.900338  0.307143     48.0     81
2020     6.844195  0.440476     49.0     76
2021     7.192921  0.322619     50.0     81
2022     5.925476  0.264286     45.0     76
2023     7.493332  0.445238     53.0     81
2024     6.833024  0.401190     51.0     81
humid    6.966046  0.328571     49.0     81
main     7.027094  0.422619     52.0     81
outside  7.053385  0.446429     52.0     81
terrain period        area      rmse      rho  correct  pairs
  main     Balkans  4.483188 0.700000      8.0     10
  main Carpathians  8.945852 0.285714     18.0     28
  main        Harz  3.224603 0.314286      9.0     15
  main     Sudetes 10.779503 0.452381     18.0     28
             rmse       rho  correct  pairs
period                                     
2017     6.857298  0.361905     51.0     81
2018     6.552768  0.522619     55.0     81
2019     6.774204  0.271429     50.0     81
2020     6.688008  0.476190     51.0     76
2021     7.086954  0.346429     51.0     81
2022     5.703569  0.457143     53.0     76
2023     7.347159  0.376190     52.0     81
2024     6.655248  0.363095     50.0     81
humid    6.890918  0.307143     50.0     81
main     6.858286  0.438095     53.0     81
outside  6.909797  0.408333     52.0     81
dem period        area      rmse      rho  correct  pairs
  main     Balkans  4.760328 0.900000      9.0     10
  main Carpathians  9.527086 0.119048     16.0     28
  main        Harz  3.159671 0.314286      9.0     15
  main     Sudetes 10.542637 0.523810     19.0     28
             rmse       rho  correct  pairs
period                                     
2017     7.000137  0.398810     52.0     81
2018     6.669441  0.492857     54.0     81
2019     6.880880  0.378571     51.0     81
2020     6.871536  0.502381     50.0     76
2021     7.149508  0.365476     51.0     81
2022     5.818439  0.395238     51.0     76
2023     7.489369  0.439286     52.0     81
2024     6.793554  0.426190     52.0     81
humid    6.892701  0.405952     52.0     81
main     6.997431  0.464286     53.0     81
outside  7.049658  0.452381     52.0     81
aligned period        area      rmse      rho  correct  pairs
  main     Balkans  4.980884 0.900000      9.0     10
  main Carpathians  9.585173 0.166667     17.0     28
  main        Harz  3.222718 0.314286      9.0     15
  main     Sudetes 10.831281 0.523810     19.0     28
             rmse       rho  correct  pairs
period                                     
2017     7.141595  0.398810     52.0     81
2018     6.786059  0.510714     55.0     81
2019     7.010103  0.403571     52.0     81
2020     6.936501  0.532143     51.0     76
2021     7.323876  0.341667     51.0     81
2022     5.989109  0.365476     50.0     76
2023     7.626947  0.439286     52.0     81
2024     6.949202  0.401190     51.0     81
humid    7.056117  0.376190     51.0     81
main     7.155014  0.476190     54.0     81
outside  7.185364  0.440476     51.0     81
```
