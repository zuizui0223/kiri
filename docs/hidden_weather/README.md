# Weather-dependent corrections during upper-cloud masking

[Humidity extraction](https://github.com/zuizui0223/kiri/actions/runs/51988835706) · [Prediction and validation](https://github.com/zuizui0223/kiri/actions/runs/51989080011) · [Regional reference](../hidden_adaptive/README.md)

## Design

Use frozen opposite-year, held-out mountain tree probabilities and the previously estimated regional weights. No new outcome-based fitting. Reproduce each regional reference prediction within 1e-10. Reuse the previously evaluated 2024–25 panel. Landsat forest brightness is a proxy and cannot independently identify a low cloud layer under overcast. Artificial masks use observations from the other year as masks on visible scenes.

On masked epochs only, add the following signed terms.

* Wind speed ≥5 m/s and estimated RH ≥90%. Use tanh of the site's rise above terrain 1–3 km upwind divided by 250 m. Wind is from the lowest ERA5 level. Humidity uses ERA5 specific humidity and temperature at the nearest model level with standard-atmosphere pressure at its height. This approximation can shift cases near the threshold.
* Wind speed ≤2 m/s and an inversion at or above the site. Use tanh of positive valley depth divided by 200 m. The inversion is the strongest rise of at least 0.3 K across two model-level intervals within the lowest 3 km.
* Detected liquid cloud base within 250 m vertically. Use site elevation minus base height divided by 250 m.

Clip the sum to [−1,1]. Active epochs have at least one nonzero term. Center the sum across active site-times within the mountain, weighting by 4p(1−p) and each epoch's contribution to its site's frequency. Multiply the centered signal by 0.05 × 4p(1−p), or 0.025 for half_step. Corrections are zero outside the active set and bounded by 0.10. Apply the resulting frequency increments with the original regional weights. Preserve the full eligible grid mean before matching evaluation sites. In the Landsat panel use equal month weights at 10:30 JST. Artificial controls use equal epoch weights.

Adaptive denotes the prior regional model. Local denotes the previous site-weight model. Weather is the primary candidate. Omission runs recalculate centering on their reduced active set. MAE is site-weighted in percentage points. Rho averages Spearman correlations equally over mountains. Paired changes are model minus ref, with 10,000 whole-mountain bootstrap draws and fixed predictions. The min10 panel uses the earlier refit excluding five-site Ishizuchi. Site and event tables are in the workflow artifacts.

## Decision

Retain the regional model. The weather correction activated at 12,644 of 51,609 masked site-times on the nine full mountain grids. The maximum absolute site-frequency shift was 0.446 percentage points. MAE changed by +0.00322 pp and macro rho by +0.00030. Both bootstrap intervals include zero. Daisetsu alone improved on both outcomes. With Ishizuchi omitted and the regional strength refitted, neither aggregate metric improved. Halving the increment did not produce joint gains. Removing the base term lowered MAE slightly but gave up the rank gain. Artificial masking showed small joint gains in 2024 only. Do not use these results to change the public product.
