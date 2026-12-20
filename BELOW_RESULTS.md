# Surface saturation below the lowest model level

[Protocol](BELOW_PLAN.md) · [ERA5](https://github.com/zuizui0223/kiri/actions/runs/50559063206) · [Primary run](https://github.com/zuizui0223/kiri/actions/runs/50559210413) · [Replay and controls](https://github.com/zuizui0223/kiri/actions/runs/50559299756)

Same exploratory 64 sites in ten geographic windows as RANGE_RESULTS. ERA5 retrieval covered 193 paired sites. Solar day and night are defined by positive and nonpositive solar elevation. A matched regional mean comparison of station deviations in percentage points gives the following.

|Period|Model|RMSE|Spearman|Correct pairs|
|---|---|---:|---:|---:|
|Day|Original|2.771|−.206|83/187|
|Day|Surface only blend|2.433|−.091|95/187|
|Day|Lapse blend (full daytime)|1.779|−.060|95/187|
|Night|Original|6.256|−.325|68/184|
|Night|Lapse blend|4.589|−.339|70/184|
|Night|Plus inversion|6.081|−.317|66/184|
|Night|Plus cold pooling|7.373|−.339|66/184|

Day RMSE change −0.992 pp (95% regional bootstrap −1.497 to −0.490), rho +.146 (+.010 to +.331). Night RMSE change +1.117 pp (+.092 to +2.169), rho −.014 (−.150 to +.127). Both metrics improved in five regions by day and one by night. Within 125 km pair concordance fell 15→14 and 10→8 of 30. No deployment. The saturation-only daytime rho of .278 is exploratory. Observations are 2023–24, MCI 1991–2020 and the saturation proxy a sparse sample of two earlier years. This is not a reconstructed long-term normal or direct measurement of valley fog.

## Post-hoc controls

Halving MCI alone gave lower centered RMSE (day 1.587, night 3.190), preserving ranks. Replacing each station saturation proxy with its regional mean while keeping the local blend weight gave 1.710 and 3.906. After 5,000 permutations of saturation within regions retaining each location's weight, the one-sided fractions favoring the shuffled score (including the observed arrangement) were .136 for daytime RMSE and .186 for rho. Night RMSE was worse than almost every shuffle. Spatially correct placement of these estimates is not supported. Region resampling and within-region shuffling answer different questions.

Run python below_score.py with numpy, scipy and pandas at repository root for the saved [features](results/saturation.csv) and [original summary](results/below_summary.csv). The script checks reproduction before printing permutation diagnostics. Saturation is a heuristic score, with nighttime stability weighted by exp(−speed/3 − boundary-layer height/250). Raw extraction uses below_env.py.
