# ML-v0.7 completed: shrinkage dominates; residual physical information is not uniformly established

Run 49057979932 completed successfully. Augmented-night HGB, common evaluation rows, Brier skill pure / half constant training prevalence / half physical:
- 2018 all (13908/205): .11123572 / .24035418 / .24904557.
- 2019 main (17169/159): -.02029296 / .02672054 / .03452282.
- 2019 elevation-stratified (13864/200): .04512563 / .14453106 / .15040286.
- 2020 regional (14823/144): .06999311 / .05430332 / .08053966.
- 2023 outside (6188/62): -.59464336 / -.12210819 / -.12020579.

Half physical improves point Brier versus half constant in all five; only 2020 has a positive station-cluster interval for that equal-weight comparison. 2018 constant shrinkage reproduces 93.7% of the BSS increment of half physical over pure HGB (descriptive, not causal attribution). With separately optimized 2024 OOF weights, physical (ML weight .677058) exceeds optimized constant-prior (ML weight .804718) and optimized constant-physical-mean (.800407) on all five point estimates; station-cluster gain intervals positive in four, 2023 includes zero. Different learned weights mean this is not a pure information comparison. Optimized HGB/XGB ensemble has zero XGB weight in augmented night calibration, so is identical to pure HGB, not an effective competing ensemble. 2023 absolute BSS remains negative even after mixing. No universal calibrated model.

2018 full scheduled-calendar rank for half physical .415721 vs pure/half constant .386385, difference .029336, 183 eligible sites, station bootstrap interval [-.027046,.082497]. At >=1500m, rank .607482 vs .576404, difference .031078, 31 eligible sites, interval [-.097208,.180278]. Site exposure improvement is not established. 2019 panels may overlap; every panel in this diagnostic was previously inspected. No pooled independence or causal claim. These results distinguish a useful regularization effect from more limited evidence of complementary physical structure. ML-v0.6 still running at this checkpoint; local challenge V0.8 separately launched to assess within-native-cell conditional ranking.
