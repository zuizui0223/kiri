# Japan basin geometry replay

Supersedes interpretation of the old both-term predictor as terrain. Use the static basin15 field, keeping first-record probabilities only in a legacy audit. Fit frequency coefficients on 2022 outside each target region, then apply to reused Japanese evaluation years (2025 through Aug 24). Local results from the three workflow inputs named in japan-corrected-basin.yml. Run from repository root with inputs extracted to the workflow paths.

Base recalibrates raw risk. Contrast adds the budget vs raw logit difference of station means. Geom adds terrain and refits. Joint also uses budget timing. All reconcile means on recorded support retrospectively. Scores use pooled AP, equal-region mean Spearman correlation (>=3 stations, defined ranks), and station MAE in percentage points. Intervals resample stations within region in pairs 2,000 times with fixed fits. Undefined correlations are omitted. North has only three sites. Eligible means area > 0, including coastal stations.

Geometry lowers AP and raises MAE in both years vs contrast. Central MAE rises most (0.374 to 0.528 and 0.341 to 0.485 pp). Southwest holdout reverses the fitted terrain sign. Eligible rank remains negative. Retain contrast for external testing only. No new-site confirmation, no pixel accuracy claim, no product update.
