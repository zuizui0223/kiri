# Retain regional ranks and estimate the mean and spread separately

[Regional comparison](https://github.com/zuizui0223/kiri/actions/runs/52038263176) and [additional constant-scale controls](https://github.com/zuizui0223/kiri/actions/runs/52038364902). See the [three-sensor pilot](../vertical_overlap/README.md) for training labels and limitations.

The prior 10:30 JST regional model provides the centered site pattern divided by its within-area standard deviation. Only its location and scale change. All methods must reproduce the original rank vector including ties on the full grid. Mean and spread are computed before selecting the 321 Landsat sites. Scores are MAE in percentage points weighted by sites and mean within-mountain Spearman correlation weighted by mountain. Rank preservation is a mathematical constraint.

The original mean is the visible-only regional mean. The alternative mean comes from replacing obscured events by the frozen pooled predictions from six CloudSat/CALIPSO and EarthCARE tracks. The alternative SD is that of the completed site frequencies using a separate pooled tree fitted with ERA5 liquid water and RH only. In every calibrated variant, estimate one additive offset as the median across training mountains of their mean Landsat-minus-completed residual on matched pixels. Use the visible field instead for the original-mean controls. Exclude the full test fold, leaving 6–8 training mountains. No test area outcome enters its offset. The offset does use Landsat labels elsewhere, so this measures transfer to the Landsat brightness proxy. The sensor tracks do not supply direct Japanese sub-cloud validation.

## Results

Changing the mean and spread without calibration gave 6.925 pp vs 6.908 for the original model. The exploratory calibrated combination reduced error to 4.643 pp, with a 95% paired area bootstrap difference of −4.336 to −0.527 pp. It improved five of nine areas. Removing Ishizuchi and refitting yielded 4.444 vs 6.853 pp. The existing rank stayed unchanged. The spread-only option keeps the original mean and gave 6.555 pp (seven wins, interval includes zero).

Calibrating the satellite mean alone gave 5.364 pp. Adding the moisture-based SD improved eight mountains over this control. After observing compression factors of 0.57–0.75 we also tested uniform 1/2 and 2/3 scales. The difference against 2/3 was −0.024 pp (−0.133 to +0.088). This does not establish a unique advantage of the moisture-dependent scale. The panels have been reused and the 10,000 bootstrap draws hold fits fixed. Evaluate on new mountains before changing a release.

## File guide

Metrics contains comparisons to multiple references. Use ref=base for the original regional baseline. The calibrated model uses the corrected satellite mean and moisture spread. Mean, spread and both are the uncalibrated variants. Base_cal and spread_cal apply the visible-field offset. Mean_cal changes the mean with calibration while retaining original spread. Controls contains target and realized moments as fractions. Folds contains the offsets in fractions. The rank-validation artifact includes site predictions.

Values here use run 52038364902. A local refit of the moisture tree gave 4.645 pp for the calibrated combination, with identical ranks and win counts. The cause of the small numeric difference is unresolved.
