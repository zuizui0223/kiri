# Upper-cloud occlusion pilot for slope-cloud-v1.2

[Actions run 51953618048](https://github.com/zuizui0223/kiri/actions/runs/51953618048) on cdc98b9. Research branch only. The public 500 m raster and thresholds remain unchanged.

## What is measured

* May–October 2024 and 2025, selected daytime Himawari-9 P2 epochs. The matched baseline repeats the V1.2 rule with a restricted clear-reference window, retaining obscured samples as zero contribution. Visible skips them. The actual released warm, warm_corrected and warm_1030 rasters cover a longer period. Their ZIP checksum is verified by the workflow.
* A histogram gradient boosting tree uses ERA5 model-level cloud fraction and liquid profiles, a derived cloud-base proxy, wind-relative DEM rise and barrier, elevation, month, hour and wind speed. Only obscured entries are replaced by probabilities. A common satellite reference window is used across years. Exclusions apply to supervised training.
* Airport evaluation uses reported SCT or greater layers with base at most 2 km AGL within 15 minutes. Ground trees learn on obscured reports in the opposite year outside the test spatial fold. Airport macro correlations refer to 2-degree blocks with at least 3 sites. Whole-period airport scores require 30 matches. A BKN/OVC sensitivity uses the same predictions. Ground cloud layers and satellite-visible low clouds have different definitions.
* On slopes, ground_completed transfers the opposite-year airport model. sat_completed transfers a model learned from visible slope labels in other mountain folds and the opposite year. Neither sees direct labels underneath real mountain overcast. Artificial masking uses the other year's same calendar slot at the same location as a mask on visible observations. It tests recovery under simulated missingness.
* The separate Landsat comparison uses a forest brightness proxy at 321 locations with six months of 10:30 support. It can include high clouds. Year 0 pools the two years with equal month weights. MAE is site-weighted in percentage points. Macro rho is the equal-area mean of within-mountain Spearman correlations (at least five sites per mountain). Bootstrap differences are candidate minus reference with 3,000 paired area draws and fixed fits. The rho rows of bootstrap.csv refer to macro rho.

## Findings

Ground Brier scores for 11,183 and 9,929 obscured reports were 0.151 and 0.160 versus 0.240 and 0.247 for the training prevalence. Removing vertical profiles increased them to 0.176 and 0.185. Removing cloud-base features gave 0.153 and 0.161. Terrain effects were inconsistent. Correlated features limit attribution. Against ground reports, airport_release MAE fell from 40.79 to 10.12 pp and 38.29 to 10.09 pp. The conditional product gave 27.98 and 25.39 pp.

Against Landsat, sat_completed changed MAE from 16.56 to 13.02 pp and macro rho from 0.542 to 0.654 relative to released1030. Seven of nine mountains improved in rank. The matched baseline gave 17.58 pp and 0.557. Dropping hidden observations gave 7.57 pp and 0.580. Transferring ground probabilities directly gave 22.39 pp and 0.607. This is evidence for a spatial signal, with substantial sensitivity to the reference and error metric.

The paired Landsat differences were −3.53 pp (95% interval −6.67 to −0.26) and +0.111 (+0.009 to +0.272). An exploratory minimum of ten sites drops Ishizuchi (n=5). Mean rank improvement falls to +0.038 (−0.003 to +0.078, seed 1226, 3000 draws of eight areas with replacement).

With artificial masking on 1,042 sites in 16 mountains, zero to filled MAE changed from 21.31 to 2.97 pp and 20.41 to 3.31 pp. Rank gains of 0.009 and 0.007 both had intervals spanning zero. Visible-only rank exceeded filled in both years. Do not promote the candidate without independent mountain cloud-layer observations.

## Files

Metrics, hidden scores, area ranks and bootstrap intervals are from the validation artifact. mountains.csv gives local summaries, mountain_sites.csv adds coordinates to the Landsat comparison. Full site and epoch data are in hidden-validation and hidden-fit on Actions, subject to artifact retention. Rebuild upstream inputs after expiry and update artifact run IDs in hidden-fit.yml. Use this run in place of 51953231387, which skipped artificial masks due to an incorrect year pairing and scaled the bootstrap counts in error.
