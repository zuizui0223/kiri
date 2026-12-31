# RF41A4, RF43 and RF44 — checkpoint, 2027-01-01 JST

Public RealFog Japan v1.2 remains unchanged.

## RF41A4
[Completed run](https://github.com/zuizui0223/kiri/actions/runs/53022581908): 4,760 records, 251 taxa nationwide, 284 records/81 taxa in >=600 m target mountain domain, 177 records/44 taxa matched to original atlas choice taxa; only two Hymenophyllum records. No eligible regional or local matched sets. No independent biological result.

## RF43
[Run](https://github.com/zuizui0223/kiri/actions/runs/53026951935), acquisition/evaluation in progress when this checkpoint was written.
New source: the Ministry of the Environment's 2nd and 3rd National Survey on the Natural Environment vegetation observations (common species DOI 10.15468/nuj587, rare species DOI 10.15468/7qtsc9, 1957–1988). Original atlas is based on specimens (Nitta et al. 2022 DOI 10.6084/m9.figshare.16655263.v2). Distinct sampling source, but historical observations cannot prove temporal stability. Also acquire post-atlas 2023–26 observations and specimens, and separately 2000–22 human observations (possible overlap with atlas not ruled out). Regional test uses full original 20km atlas cells, known accuracy <=5 km and projected uncertainty buffer within cell. Local arm uses known <=500m coordinates in v1.2 mountain raster. Separate source panels and same effort-matched controls; no non-detection claims from absence in occurrence datasets. Rare survey not a representative target-group sampling source. Source metadata and coverage audited. No coordinates published.

## RF44
[GitHub Actions](https://github.com/zuizui0223/kiri/actions/runs/53027274188); local replay successful before workflow completion. Independent geographic folds of *camera calibration*, not new camera sites. Same original camera AI fractional slope-obscuration data. 9 regions, 333 camera/altitude/hour groups, 48,803 labels in 20km atlas-covered cells. Rausu, Daisenji and Karasugasen omitted because no covered atlas cell; Hiruzen retained. Trait pool 40 species/infraspecific taxa with filmy lamina, no choice-set coverage restriction. Out-of-block ecological residual from log-odds filmy richness adjusting climate, terrain, survey effort and v1.2. Compare held-region physical-only ridge camera correction with same model plus one biological residual; 99 placebos with range-size-matched randomly chosen non-filmy taxa. Fixed penalty and equal weight per training region. No camera test label used in training.

| Arm | Region-macro MSE | Region-macro MAE |
|---|---:|---:|
| v1.2 | 0.005331 | 0.049380 |
| intercept | 0.004987 | 0.057128 |
| physical | 0.005132 | 0.055983 |
| physical + filmy | 0.005004 | 0.054998 |

Physical+filmy vs physical delta MSE -0.00012784, 95% region bootstrap interval [-0.00086368, +0.00063883]; 5/9 regions improve. 20/99 placebo predictors perform at least as well. v1.2 still best on MAE, intercept-only slightly better MSE than full model. No justification for replacing published frequency estimates or claiming a specific biological contribution. Retrospective mean fractional slope obscuration during observed time slots, not long-term measured ground-level fog frequency. This is an inverse ecological residual diagnostic, not true reinforcement learning or inverse RL (no sequential actions or revealed rewards). No product modified.
