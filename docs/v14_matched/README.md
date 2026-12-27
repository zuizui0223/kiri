# Condensation predictors at a matched regional mean

[Source fits](https://github.com/zuizui0223/kiri/actions/runs/52062119001) and [paired analysis](https://github.com/zuizui0223/kiri/actions/runs/52072140061). Exploratory model comparison. No release change.

Use the original year, month and region held-out predictions. Mountain outcomes are visible Himawari detections under artificial masking. Each year has 1,042 sites in 16 areas. Airport reports are evaluated separately. Average years within region before resampling 20,000 times by region, keeping fitted predictions fixed. Intervals are descriptive following exploration of the four factor groups. MAE is in percentage points. Rank is mean within-area Spearman rho.

Changing only the mean policy from fixed_base to half_base reduces mountain MAE from 5.0474 to 4.4175 with unchanged rho. Adding upstream LCL gap and saturation gives 4.3930 and a rho increase of 0.001405. The MAE change interval includes zero for that comparison. Matching the exact half_base mean (L_same_mean) gives 4.3959, a difference of −0.02163 (−0.04584 to −0.00041), and rho gain 0.001405 (0.000385 to 0.002415). Eight areas improved both in the two-year average, but only Kii and Yatsugatake did so in both years. Airport rank worsened in 2025. Only two airport groups were scorable in both years. These results do not validate the effect under actual upper clouds in mountains.

Summary rows use candidate minus reference. See the Actions artifact for all 400 area comparisons. Q is upstream moisture, W forced ascent, L condensation and saturation, I inversion cap. Factor bootstrap uses the original fixed-mean Shapley comparisons.
