# Within-mountain redistribution under fixed area means

[ERA5 inversion extraction](https://github.com/zuizui0223/kiri/actions/runs/51958952232) · [Site features](https://github.com/zuizui0223/kiri/actions/runs/51959148209) · [Scoring](https://github.com/zuizui0223/kiri/actions/runs/51959399078) · [Regional reference](../hidden_adaptive/README.md)

**Decision.** Retain the regional reference. No mountain improved both criteria in the Landsat comparison. MAE improved at Ishizuchi and Tateyama, where rank deteriorated. Daisetsu, Iwate, Tanzawa and Yakushima improved in rank with higher error. The small Ishizuchi sample accounts for much of the macro rank decrease. Repeating training and scoring with a 10-site minimum still gives higher MAE and lower average rank. Neither artificial masking year shows improvement in both aggregate scores.

## Design

Reuse the nested grouped predictions and match the prior area-weight model scores to 1e-7 in every panel. Omit outer mountains from both stages of supervised training, including tree predictions used for training the weight regression. This reuses a benchmark and does not supply a new geographic sample. The Landsat forest brightness proxy can see high cloud. Artificial masking evaluates visible pixels under another year's mask. Each panel has separate fits.

At actual obscured 10:30 slots or simulated masked slots, summarize the following by site.

* Rise and descent relative to terrain 1–3 km upwind when wind speed is at least 1 m/s, and shelter from terrain up to 10 km upwind. Recover the 16-sector wind direction from archived elevation and barrier diagnostics, averaging tied sectors (0.55% of records).
* Height relative to surrounding terrain at 1–3 km and valley depth.
* Signed ERA5 cloud-base gap relative to the DEM with a 400 m scale, proximity with a 250 m scale and missing-base frequency.
* Strongest temperature increase over two model-level intervals in the lowest 3 km, requiring at least 0.3 K. Include occurrence, position above or below the layer, proximity and strength. ERA5 at 0.25 degrees cannot resolve all local inversions.

Center predictors within the sampled mountain grid, scale by training-site SD and limit to ±3. Fit ridge adjustments (penalty 2) to centered residuals of the regional model using predictor interactions with the full redistribution increment. Training mountains receive equal total weight and residuals use a 5 percentage point scale. Bound weights to [0,1], center the resulting increments across the full eligible mountain grid and project back to bounded frequencies if required. Assert mean drift below 1e-12 before selecting evaluation sites. The constraint applies to the full grid, not the forest subset.

## Outputs

MAE in percentage points weights sites equally. Macro Spearman rho weights mountains equally. Paired intervals use 10,000 mountain draws with fixed fits. Each comparison is model minus ref. Differences within 1e-10 count as ties for both outcomes. Local weights reached 1 at 70 of 321 evaluation sites. Ablations remove a group from the local adjustment only. No ablation beat the regional estimate on both metrics. Site predictions are in the local-results artifact. checks.csv records full-grid sizes and mean drift for each variant, with weight ranges for the full local model.
