# Horizontal timing with contrast frequency

[Run 51517243117](https://github.com/zuizui0223/kiri/actions/runs/51517243117), artifact 17740331180. The workflow downloads paired predictions from run 51490041425. Reused eastern China panel with 63,739 reports and 1,010 fog reports at 46 stations at 08 and 14 local time. Retrospective analysis on observed support. No refitting. Prior paired scores and all primary scores checked against original or exported predictions.

Within station-year add one constant on the logit scale to horizontal probabilities. Match arithmetic mean to contrast (hybrid) or midpoint between model means (half, sensitivity). Time ranks and within-site AP unchanged by construction and checked explicitly. Full hybrid inherits contrast station MAE and macro rank by construction. Regional mean Spearman uses four equally weighted quadrants. Intervals use 2000 paired station resamples stratified by quadrant, conditional on years and frozen coefficients.

|Year|Model|Pooled AP|Macro rho|MAE pp|
|---|---|---:|---:|---:|
|2021|Horizontal|.17140|.087|1.831|
|2021|Hybrid|.17155|.078|1.303|
|2021|Half|.18600|.153|1.459|
|2024|Horizontal|.19018|.138|1.711|
|2024|Hybrid|.18999|.321|1.187|
|2024|Half|.20236|.266|1.252|

MAE improvements resolved for both corrections, AP and rank differences uncertain. No formal noninferiority margin. Full hybrid AP drops relative to horizontal by .0391 and .0550 after removing Huang Shan alone. Excluding both sites above 1000 m gives AP differences of −.0468 and −.0601 (half −.0027 and −.0093). Half improves pooled AP for 45/46 single-station deletions in each year, rank for 45/46 and 46/46. These deletions are dependent sensitivity checks. Take half to fresh validation only. No product change.
