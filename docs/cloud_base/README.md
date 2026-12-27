# Transfer of cloud-base frequency calibration

[METAR validation](https://github.com/zuizui0223/kiri/actions/runs/52041882567) | [High-altitude inventory](https://github.com/zuizui0223/kiri/actions/runs/52041791435)

## Japanese airport observations

The endpoint is a report of SCT, BKN or OVC with a base 0–2000 m above ground in any of four layers, using the archived IEM reports parsed by hidden_obs.py. Use the mean of 10 and 11 JST around 10:30, only on days with both reports and available predictors at every retained airport of the group. Average monthly frequencies equally across May–October 2024–25 pooled by calendar month. These are reported cloud layers around airports. They are not direct observations at mountain grid cells or proof of low liquid water under ice. CAVOK and other clear codes are handled as in the archived parser.

Fresh sites were not scored or trained on in the preceding direct rank comparison. Use three airports each within 125 km of the Iwate, Southern Alps and Amami reference centres. The first two are mountain surroundings. Amami is an island transfer check. Airports are 48–116 km from these centres, 3–660 m ASL, with 135–178 shared days. This is a new split of an existing archive. Some underlying areas were explored in older experiments. Exclude Iwate, Yatsugatake and Tanzawa from the nine prior Landsat ranges, then refit regional weights and the satellite baseline on six development ranges. Pairwise ranking and mean offsets use 17 airports from four separate development groups. No matching test METAR outcome enters a fit. The selected regions are not statistically independent replicates of high mountains.

## Models and interpretation

* base is the refitted regional estimator. simple adds its median training-region METAR residual (+22.009 percentage points).
* control replaces the regional mean with the three-sensor completed mean plus its own median training-region METAR residual (+12.915 points). It scales within-region deviations by 2/3.
* ranked preserves the full control distribution while rearranging it by logistic pairwise scores from the regional predictor, upwind terrain, cloud-base and inversion features. The mean column in metrics is the target for control and ranked only.

Fresh macro MAE moved from 24.883 to 4.734 points. Simple calibration achieved 4.939. Relative to simple calibration only Amami favored the three-sensor approach. In the two mainland groups alone, MAE was 23.102 (base), 4.190 (simple), and 5.547 (control and ranked). Mean Spearman rho was 0.500 there and 0.667 across all three fresh groups, unchanged under every method. Ranking made no permutations on these nine sites. There was no joint gain. The previous four regions (split=test) were reused for sensitivity only. Their mean rho increased from 0.343 to 0.496, with a decrease at 11 JST. Their refitted baseline differs from the earlier nine-range fit.

## Lidar and ceilometer coverage

[ACTRIS Cloudnet sample](https://github.com/zuizui0223/kiri/actions/runs/52042044383) via the [Cloudnet API](https://docs.cloudnet.fmi.fi/api/data-portal.html). The ACTRIS Cloud remote sensing data centre unit provides these classification products. The artifact manifest lists source URLs for 2,228 site-days from seven sites at 500 m ASL or higher. For each available site-month sample the closest date to day 15. Of 199,136 time profiles on 78 site-days, 86,557 had a finite nonnegative cloud base and 44,694 had a base up to 2000 m AGL. Do not infer unconditional frequency from these counts. A missing base can reflect missing coverage or clear air. The common AGL cutoff does not harmonize METAR sky cover and instrument detection. No site matched the Japanese grid, so the external profiles were excluded from model training and scoring. A Japanese slope validation with multiple independent high stations per range remains outstanding. No release change.
