# Thermal cloud-layer assignment outside the Alps

Exploratory paired comparison on the same 27 stations and four regions used in [earlier investigations](REGION_CV.md). No fitting to fog observations. Morning station fog for 2023–24 is compared with a daytime index. Scores are centered within each region and averaged equally, with concordant pairs pooled. Lower RMSE in percentage points and higher Spearman correlation are desirable.

- base uses unchanged MCI. full is the previous B10 temperature contrast.
- geometry applies a station-level ERA5 contact threshold of 0.10 to Landsat cloud-mask contrasts.
- layer matches each cloudy pixel to the closest ERA5 layer-top temperature in the station column. Layers are contiguous cloud fractions ≥0.10 on a 50 m interpolation grid from −2 to +12 km relative to station elevation. A match contributes only when the layer spans station elevation, weighted by exp(−0.5 × (temperature difference / 5 K)²). The contact and upper-cloud weights and five-scene prior remain fixed. Unavailable tiles retain the original contribution.
- outside excludes both target years of imagery. Annual analyses omit each corresponding image year. humid is an alternative visibility outcome.

B10 brightness temperature and modeled cloud-layer boundaries provide indirect evidence. The 50 m increment is interpolation spacing. Truncated layers, inversions, thin clouds and multiple decks can make assignment ambiguous. The common profile for local and surrounding pixels cannot resolve horizontal variation in cloud base. Site and year reuse limits inference.

## Findings

The layer model reduced centered RMSE vs MCI in all eight annual tests but improved rank correlation in only 2019, 2023 and 2024. The previous thermal model also reduced RMSE in all eight. Main rank gains in the Balkans and Sudetes were offset by deterioration in the Carpathians. With 2023–24 imagery excluded, layer gained one correct pair over MCI, while geometry gained two. No consistent advantage of adding thermal layer assignment. Keep beta unchanged.

All usable tiles were available. Across 297 site-dates with a local cloudy pixel and a candidate layer, the mean fraction of local cloudy pixels assigned to a layer spanning station height was 57.9%. For 15.2% on average the matched lower edge was censored. These are model diagnostics, not observed fog frequencies.

[Actions run and artifact](https://github.com/zuizui0223/kiri/actions/runs/50552941551) · [analysis](layer_height.py) · [workflow](.github/workflows/layer_height.yml). Rerunning from raw inputs requires the referenced upstream artifacts before they expire.

## Run output

```
missing []
local 297 0.5791245791245792 0.15151515151515152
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
geometry period        area      rmse      rho  correct  pairs
  main     Balkans  4.981308 0.700000      8.0     10
  main Carpathians  9.219015 0.095238     16.0     28
  main        Harz  3.263380 0.314286      9.0     15
  main     Sudetes 10.737343 0.523810     19.0     28
             rmse       rho  correct  pairs
period                                     
2017     7.052837  0.350000     51.0     81
2018     6.719591  0.492857     54.0     81
2019     6.920499  0.250000     49.0     81
2020     6.864147  0.470238     50.0     76
2021     7.203974  0.322619     50.0     81
2022     5.946141  0.276190     46.0     76
2023     7.508286  0.370238     52.0     81
2024     6.850702  0.419048     52.0     81
humid    7.008439  0.283333     49.0     81
main     7.050261  0.408333     52.0     81
outside  7.066420  0.476190     54.0     81
layer period        area      rmse      rho  correct  pairs
  main     Balkans  4.940170 0.700000      8.0     10
  main Carpathians  9.216621 0.095238     16.0     28
  main        Harz  3.181899 0.314286      9.0     15
  main     Sudetes 10.758429 0.523810     19.0     28
             rmse       rho  correct  pairs
period                                     
2017     7.060331  0.344048     50.0     81
2018     6.720389  0.492857     54.0     81
2019     6.883423  0.285714     50.0     81
2020     6.831155  0.446429     49.0     76
2021     7.146182  0.322619     50.0     81
2022     5.901476  0.359524     49.0     76
2023     7.472926  0.370238     52.0     81
2024     6.840267  0.401190     51.0     81
humid    7.003195  0.283333     49.0     81
main     7.024280  0.408333     52.0     81
outside  7.044850  0.458333     53.0     81
```
