# RF40B2 / RF42: dated mountain-camera timing with frozen RealFog Japan v1.2
Date: 2027-01-01 JST. Research branch only; no release, raster, or v1.2 corrections changed.

## RF40B2
[Successful run](https://github.com/zuizui0223/kiri/actions/runs/53021049585).
Recovered the evaluation of the 48/48 ERA5 chunks from RF40B (run 52974214731) by replacing a failing finite-difference numerical derivative with the analytic derivative of the exact group-mean constrained objective. Each camera/altitude/hour group retains the v1.2 mean over sampled timestamps. Leave one of ten mountain regions out for fitting timing coefficients. 71,030 fractional slope-obscuration labels, 13 cameras/sites, 44,303 adjacent 3-hour pairs. Camera labels are AI-interpreted and not direct point visibility.

| Arm | Mean squared error | Regions improved vs v1.2 |
|---|---:|---:|
| v1.2 fixed | 0.108864 | — |
| cloud proximity | 0.086392 | 10/10 |
| humidity | 0.084300 | 9/10 |
| cloud + humidity | 0.081942 | 10/10 |
| cloud + humidity + rain | 0.078489 | 9/10 |

The full arm reduces MSE by 27.90%; region-resampling 95% interval of delta MSE [-0.04420,-0.01771]. Tateyama site: 0.156934 to 0.098154 (3312 labels). Rausu slightly deteriorates (0.069469 to 0.07043). Variables' predictive contributions are conditional comparisons, not causal effects. This evaluates event timing in previously used mountain regions with region-held-out coefficients, not long-term spatial frequency correction nor entirely new mountain sites.

## RF42
[Successful run](https://github.com/zuizui0223/kiri/actions/runs/53021958340).
Same labels and outer folds. Neighbor weather, when the adjacent sampled timestamp is exactly three hours away, contributes 50% to the symmetric smooth feature. Fixed penalty 2 for the optional transition objective. No test-site label enters its prediction or calibration. No future weather-independent forecast claim.

| Arm | Level MSE | 3-hour change MSE | 3-hour change MAE | Direction agreement |
|---|---:|---:|---:|---:|
| v1.2 | 0.108864 | 0.085727 | 0.156421 | 0.590431 |
| RF40B2 full | 0.078489 | 0.087691 | 0.176071 | 0.636378 |
| current + transition objective | 0.078824 | 0.086407 | 0.172543 | 0.637737 |
| smooth weather | 0.077377 | 0.084531 | 0.157661 | 0.637544 |
| smooth + transition | 0.077413 | 0.084532 | 0.157638 | 0.637610 |

Smooth weather is the parsimonious candidate: level MSE 28.92% lower than v1.2, and 9/10 regions improve vs RF40B2. Region-bootstrap 95% intervals for level and change MSE difference vs RF40B2 respectively [-0.001745,-0.000602] and [-0.006767,-0.000160]. Compared to v1.2, change MSE improves slightly but MAE remains slightly worse. No night-time or continuous fog-duration outcome measured. This is a retrospective reallocation of fixed frequencies; a distinct future data panel should test reliability before using it as a fog-exposure layer for ecological inference.

## RF41 independent fern panel
Initial run rejected all 3424 records because of the legacy presence status. RF41A2 ([run](https://github.com/zuizui0223/kiri/actions/runs/53022043338)) diagnosed 3424 DETECTED values. GBIF's November 2026 vocabulary migration documents DETECTED as the new equivalent of PRESENT (https://data-blog.gbif.org/post/sql-downloads-col-xr/). RF41A3 ([run](https://github.com/zuizui0223/kiri/actions/runs/53022347400)) explicitly acquires DETECTED and accepts the positive legacy/current aliases only, with known coordinate uncertainty 0–500 m unchanged. Source: iNaturalist research-grade records via GBIF DOI 10.15468/ab3s5x, Japan, 2023–25. No unobserved absences inferred; region transfer and local target-group comparison planned. The biological analysis remains exploratory, not an independent direct measurement of fog or reinforcement learning. Results pending at this checkpoint.
