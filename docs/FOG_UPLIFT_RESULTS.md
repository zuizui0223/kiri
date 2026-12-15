# Windward ascent and fog reports

[Design](FOG_UPLIFT_DESIGN.md) · [Model run and scores](https://github.com/zuizui0223/kiri/actions/runs/49477484262) · [Data](evidence/fog_uplift.json)

The direction-specific addition did not consistently improve Brier over the same-run stack or outperform both controls. Retain the existing model for comparison. No change to global outputs. The 2024 extra panel gained by day but lost at night. The opposite pattern appeared outside in 2023. Spatial intervals for upwind versus stack include zero in all four outside comparisons. Omission of 57776099999 reduced the 2024 daytime gain from 0.001250 to 0.000165 and nighttime loss from 0.001040 to 0.000018.

Regional means 2020, outside 2023, extra 2024 spatial transfer. Omit removes 98328099999 and 96207099999 from outside or 57776099999 from extra. All 46,548 observations used the same underlying contact network within each regime. Stacking adds the predictors at calibration, with the CNN architecture unchanged. Normalization used training data only. The same-run baseline can vary from earlier fits. Wind uses ERA5 10 m components at the station cell. Neither parcel trajectory nor water-vapor convergence is observed. Missing DSM cells in accepted windows inherit the earlier zero-relative-height fill.

## Within-site post hoc check

At 57776099999 the windward rise at 4050 m exceeded the approximate LCL for 15 fog reports out of 20 night observations and 13/19 day observations. Otherwise counts were 4/23 for each. LCL is 125 m per K of local nonnegative dewpoint depression. This creates a dependence on local moisture. Comparisons within LCL calipers reuse observations and are descriptive. The direction proxy also depends on wind speed. The site was selected after previous error analyses.

In JSON the within-site panel arrays contain mean site AUC, spatial lower and upper 95% bounds, count above 0.5 and count at 0.5. Each site with both classes contributes equally. Matched values count the fraction of fog versus nonfog pairs ranked correctly, ties given half credit. Event counts group positive excess first. No claim of independent validation.

[Within-site calculations](https://github.com/zuizui0223/kiri/actions/runs/49477927125). At a 100 m LCL caliper (0.8 K dewpoint-depression difference) the ascent proxy ranked the fog observation higher in 62/69 night pairs and 40/52 day pairs counting ties as half. Night includes 19 distinct fog and 19 distinct nonfog records, day 17 and 18. The pattern persisted at 50 and 200 m. [Speed control](https://github.com/zuizui0223/kiri/actions/runs/49478070791) ranked the same pairs correctly in 58/69 and 41/52 respectively. Restricting speed differences to at most 0.5 m/s leaves only 19 night pairs (8 distinct fog records) and 3 day pairs. Directional specificity remains unresolved. In JSON speed check keys give LCL and wind speed calipers, grade is signed rise over 4050 m set to zero in calm conditions.

## Influential stations

Means of predicted probabilities, estimated LCL in metres, signed speed times grade (m/s) and positive rise beyond estimated LCL (m) at 4050 m.

| Time | Station | Fog / n | Physical | Stack | Weather | Upwind | Reverse | LCL | w | Excess |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| day | 57776099999 | 17/42 | 0.0094829 | 0.1618104 | 0.1491013 | 0.2924948 | 0.1839301 | 738.4074086 | 0.3270044 | 119.8026133 |
| day | 96207099999 | 0/81 | 0.0243882 | 0.0118400 | 0.0101817 | 0.0134445 | 0.0115363 | 497.4526782 | 0.0081501 | 0.0000000 |
| day | 98328099999 | 0/50 | 0.0278296 | 0.0296100 | 0.0297108 | 0.0249268 | 0.0273135 | 514.3341825 | 0.0006370 | 4.3099210 |
| night | 57776099999 | 19/43 | 0.0116371 | 0.1704190 | 0.1272565 | 0.0957865 | 0.0551008 | 534.4858379 | 0.2761053 | 147.5680012 |
| night | 96207099999 | 0/104 | 0.0435499 | 0.1192193 | 0.0848007 | 0.0867354 | 0.0845752 | 261.2899995 | 0.0001947 | 0.0000000 |
| night | 98328099999 | 2/71 | 0.0436307 | 0.1455863 | 0.1342140 | 0.1416409 | 0.1230309 | 301.6723307 | 0.0196359 | 18.9438556 |

## Scores

| Panel | Model | Fog / n | Brier | Site RMSE | AUC | AP |
|---|---|---|---:|---:|---:|---:|
| day/extra_all | physical | 29/3363 | 0.0084352 | 0.0510798 | 0.7718749 | 0.0392234 |
| day/extra_all | stack_contact | 29/3363 | 0.0068849 | 0.0325125 | 0.9306621 | 0.4953404 |
| day/extra_all | weather | 29/3363 | 0.0070225 | 0.0340226 | 0.9293486 | 0.4480363 |
| day/extra_all | upwind | 29/3363 | 0.0056353 | 0.0181913 | 0.9291314 | 0.5684499 |
| day/extra_all | reverse | 29/3363 | 0.0069148 | 0.0292852 | 0.9353991 | 0.3669925 |
| day/extra_omit | physical | 12/3321 | 0.0035579 | 0.0114516 | 0.7839478 | 0.0456078 |
| day/extra_omit | stack_contact | 12/3321 | 0.0035834 | 0.0110495 | 0.8401582 | 0.1394634 |
| day/extra_omit | weather | 12/3321 | 0.0036135 | 0.0110442 | 0.8387479 | 0.1267962 |
| day/extra_omit | upwind | 12/3321 | 0.0034185 | 0.0115314 | 0.8367583 | 0.1988412 |
| day/extra_omit | reverse | 12/3321 | 0.0034617 | 0.0092140 | 0.8565025 | 0.1539155 |
| day/outside_all | physical | 53/6407 | 0.0079890 | 0.0203995 | 0.7631977 | 0.0580347 |
| day/outside_all | stack_contact | 53/6407 | 0.0081709 | 0.0274383 | 0.8899935 | 0.0863015 |
| day/outside_all | weather | 53/6407 | 0.0080903 | 0.0262872 | 0.8918138 | 0.0884463 |
| day/outside_all | upwind | 53/6407 | 0.0084140 | 0.0287651 | 0.8886484 | 0.1055875 |
| day/outside_all | reverse | 53/6407 | 0.0076330 | 0.0197500 | 0.9005648 | 0.1452967 |
| day/outside_omit | physical | 53/6276 | 0.0081296 | 0.0202634 | 0.7678787 | 0.0674392 |
| day/outside_omit | stack_contact | 53/6276 | 0.0083213 | 0.0275300 | 0.8932566 | 0.0889257 |
| day/outside_omit | weather | 53/6276 | 0.0082402 | 0.0263647 | 0.8949727 | 0.0909489 |
| day/outside_omit | upwind | 53/6276 | 0.0085739 | 0.0289175 | 0.8922106 | 0.1078232 |
| day/outside_omit | reverse | 53/6276 | 0.0077754 | 0.0197242 | 0.9036896 | 0.1484244 |
| day/regional_all | physical | 63/12985 | 0.0047902 | 0.0112808 | 0.7599400 | 0.0320139 |
| day/regional_all | stack_contact | 63/12985 | 0.0047257 | 0.0103834 | 0.9304631 | 0.0534413 |
| day/regional_all | weather | 63/12985 | 0.0047084 | 0.0103700 | 0.9325305 | 0.0574095 |
| day/regional_all | upwind | 63/12985 | 0.0046973 | 0.0098263 | 0.9333572 | 0.0598830 |
| day/regional_all | reverse | 63/12985 | 0.0047117 | 0.0100723 | 0.9334616 | 0.0568331 |
| night/extra_all | physical | 42/2946 | 0.0140067 | 0.0609530 | 0.6382166 | 0.0384720 |
| night/extra_all | stack_contact | 42/2946 | 0.0111878 | 0.0405222 | 0.8794848 | 0.3876151 |
| night/extra_all | weather | 42/2946 | 0.0116688 | 0.0457381 | 0.8772055 | 0.3470765 |
| night/extra_all | upwind | 42/2946 | 0.0122281 | 0.0497448 | 0.8647924 | 0.2786956 |
| night/extra_all | reverse | 42/2946 | 0.0127880 | 0.0547355 | 0.8476650 | 0.2150045 |
| night/extra_omit | physical | 23/2903 | 0.0078569 | 0.0204331 | 0.7252717 | 0.0497219 |
| night/extra_omit | stack_contact | 23/2903 | 0.0075572 | 0.0182280 | 0.7912289 | 0.1011053 |
| night/extra_omit | weather | 23/2903 | 0.0075292 | 0.0181783 | 0.8000151 | 0.1067056 |
| night/extra_omit | upwind | 23/2903 | 0.0075754 | 0.0184919 | 0.7861111 | 0.0985183 |
| night/extra_omit | reverse | 23/2903 | 0.0075439 | 0.0181866 | 0.7842089 | 0.1053404 |
| night/outside_all | physical | 62/6024 | 0.0101451 | 0.0291347 | 0.7231593 | 0.0421741 |
| night/outside_all | stack_contact | 62/6024 | 0.0118055 | 0.0364189 | 0.8470014 | 0.0618328 |
| night/outside_all | weather | 62/6024 | 0.0113233 | 0.0338982 | 0.8520874 | 0.0601633 |
| night/outside_all | upwind | 62/6024 | 0.0114317 | 0.0341909 | 0.8503614 | 0.0611281 |
| night/outside_all | reverse | 62/6024 | 0.0113438 | 0.0332608 | 0.8457922 | 0.0570715 |
| night/outside_omit | physical | 60/5849 | 0.0100386 | 0.0290462 | 0.7239348 | 0.0481917 |
| night/outside_omit | stack_contact | 60/5849 | 0.0103128 | 0.0320645 | 0.8623596 | 0.0931160 |
| night/outside_omit | weather | 60/5849 | 0.0102456 | 0.0309714 | 0.8659037 | 0.0829745 |
| night/outside_omit | upwind | 60/5849 | 0.0102188 | 0.0309279 | 0.8643721 | 0.0957282 |
| night/outside_omit | reverse | 60/5849 | 0.0102813 | 0.0306968 | 0.8593683 | 0.0790041 |
| night/regional_all | physical | 144/14823 | 0.0091343 | 0.0139535 | 0.7693488 | 0.1054384 |
| night/regional_all | stack_contact | 144/14823 | 0.0084769 | 0.0125110 | 0.9293142 | 0.2108620 |
| night/regional_all | weather | 144/14823 | 0.0084546 | 0.0124788 | 0.9301724 | 0.2137239 |
| night/regional_all | upwind | 144/14823 | 0.0084542 | 0.0124838 | 0.9300049 | 0.2166025 |
| night/regional_all | reverse | 144/14823 | 0.0084218 | 0.0123647 | 0.9319460 | 0.2159548 |

## Paired gains

Positive favors upwind. Separate 95% percentile intervals use 2,000 paired two-degree block or UTC date resamples conditional on fitted predictions. No multiplicity adjustment.

| Panel | Comparison | Brier gain | Spatial | Date | Spatial RMSE gain |
|---|---|---:|---|---|---|
| day/extra_all | physical-upwind | 0.0027999 | -0.0002722 to 0.0088704 | 0.0011219 to 0.0045651 | -0.0032116 to 0.0616101 |
| day/extra_all | stack_contact-upwind | 0.0012496 | -0.0000655 to 0.0037599 | 0.0002783 to 0.0022098 | -0.0024596 to 0.0283094 |
| day/extra_all | weather-upwind | 0.0013873 | -0.0000557 to 0.0041612 | 0.0003404 to 0.0024202 | -0.0023716 to 0.0310637 |
| day/extra_all | reverse-upwind | 0.0012795 | -0.0002205 to 0.0041551 | 0.0002124 to 0.0023266 | -0.0044186 to 0.0231513 |
| day/extra_omit | physical-upwind | 0.0001393 | -0.0003478 to 0.0008846 | -0.0003890 to 0.0010416 | -0.0044784 to 0.0042215 |
| day/extra_omit | stack_contact-upwind | 0.0001649 | -0.0001472 to 0.0005996 | -0.0001698 to 0.0007238 | -0.0035296 to 0.0021577 |
| day/extra_omit | weather-upwind | 0.0001950 | -0.0001359 to 0.0006785 | -0.0001571 to 0.0007887 | -0.0033964 to 0.0020735 |
| day/extra_omit | reverse-upwind | 0.0000432 | -0.0003100 to 0.0005132 | -0.0003373 to 0.0006301 | -0.0054951 to 0.0002806 |
| day/outside_all | physical-upwind | -0.0004250 | -0.0020168 to 0.0005841 | -0.0009544 to 0.0002222 | -0.0240990 to 0.0023588 |
| day/outside_all | stack_contact-upwind | -0.0002431 | -0.0006784 to 0.0000554 | -0.0005960 to 0.0001579 | -0.0055009 to 0.0013194 |
| day/outside_all | weather-upwind | -0.0003237 | -0.0008642 to 0.0000552 | -0.0006820 to 0.0000794 | -0.0058060 to 0.0011617 |
| day/outside_all | reverse-upwind | -0.0007810 | -0.0020638 to -0.0000272 | -0.0011095 to -0.0004293 | -0.0207587 to 0.0001971 |
| day/outside_omit | physical-upwind | -0.0004443 | -0.0020328 to 0.0006332 | -0.0009849 to 0.0002158 | -0.0239505 to 0.0022572 |
| day/outside_omit | stack_contact-upwind | -0.0002526 | -0.0007043 to 0.0000838 | -0.0006162 to 0.0001573 | -0.0054972 to 0.0014371 |
| day/outside_omit | weather-upwind | -0.0003337 | -0.0008738 to 0.0000696 | -0.0006983 to 0.0000770 | -0.0059970 to 0.0011911 |
| day/outside_omit | reverse-upwind | -0.0007985 | -0.0021032 to -0.0000214 | -0.0011342 to -0.0004378 | -0.0204749 to 0.0001318 |
| day/regional_all | physical-upwind | 0.0000930 | 0.0000276 to 0.0001658 | 0.0000028 to 0.0001800 | 0.0004231 to 0.0026034 |
| day/regional_all | stack_contact-upwind | 0.0000284 | -0.0000081 to 0.0000693 | -0.0000120 to 0.0000754 | -0.0000834 to 0.0013667 |
| day/regional_all | weather-upwind | 0.0000111 | -0.0000241 to 0.0000490 | -0.0000299 to 0.0000586 | -0.0000975 to 0.0013440 |
| day/regional_all | reverse-upwind | 0.0000145 | -0.0000077 to 0.0000419 | -0.0000193 to 0.0000588 | -0.0000160 to 0.0005462 |
| night/extra_all | physical-upwind | 0.0017786 | -0.0001484 to 0.0054217 | 0.0008141 to 0.0028792 | -0.0003402 to 0.0200970 |
| night/extra_all | stack_contact-upwind | -0.0010403 | -0.0034769 to 0.0000917 | -0.0015958 to -0.0004951 | -0.0172523 to 0.0006393 |
| night/extra_all | weather-upwind | -0.0005593 | -0.0017956 to 0.0000254 | -0.0008943 to -0.0002483 | -0.0073327 to 0.0001742 |
| night/extra_all | reverse-upwind | 0.0005599 | -0.0000941 to 0.0019695 | 0.0002294 to 0.0008920 | -0.0006609 to 0.0094381 |
| night/extra_omit | physical-upwind | 0.0002815 | -0.0002854 to 0.0007540 | -0.0002070 to 0.0008171 | -0.0012951 to 0.0061390 |
| night/extra_omit | stack_contact-upwind | -0.0000182 | -0.0001554 to 0.0001251 | -0.0001555 to 0.0001251 | -0.0013563 to 0.0009643 |
| night/extra_omit | weather-upwind | -0.0000462 | -0.0001629 to 0.0000439 | -0.0001333 to 0.0000257 | -0.0010127 to 0.0002344 |
| night/extra_omit | reverse-upwind | -0.0000314 | -0.0001280 to 0.0000413 | -0.0001284 to 0.0000467 | -0.0007713 to 0.0001078 |
| night/outside_all | physical-upwind | -0.0012866 | -0.0031403 to 0.0000637 | -0.0020304 to -0.0006564 | -0.0103230 to -0.0006672 |
| night/outside_all | stack_contact-upwind | 0.0003737 | -0.0001314 to 0.0010269 | -0.0000072 to 0.0006873 | -0.0004230 to 0.0054623 |
| night/outside_all | weather-upwind | -0.0001084 | -0.0003709 to 0.0001699 | -0.0002518 to 0.0000214 | -0.0009543 to 0.0003816 |
| night/outside_all | reverse-upwind | -0.0000880 | -0.0003634 to 0.0001305 | -0.0003773 to 0.0002340 | -0.0024793 to 0.0001328 |
| night/outside_omit | physical-upwind | -0.0001803 | -0.0008155 to 0.0004611 | -0.0007413 to 0.0003689 | -0.0039162 to 0.0012609 |
| night/outside_omit | stack_contact-upwind | 0.0000939 | -0.0002148 to 0.0005474 | -0.0002873 to 0.0003906 | -0.0008756 to 0.0041128 |
| night/outside_omit | weather-upwind | 0.0000267 | -0.0001467 to 0.0002537 | -0.0001243 to 0.0001678 | -0.0003698 to 0.0006591 |
| night/outside_omit | reverse-upwind | 0.0000625 | -0.0000627 to 0.0001970 | -0.0001886 to 0.0003542 | -0.0010544 to 0.0002870 |
| night/regional_all | physical-upwind | 0.0006801 | 0.0002872 to 0.0011141 | 0.0001793 to 0.0014608 | 0.0005119 to 0.0027393 |
| night/regional_all | stack_contact-upwind | 0.0000226 | -0.0000760 to 0.0001155 | -0.0000620 to 0.0001172 | -0.0002065 to 0.0002428 |
| night/regional_all | weather-upwind | 0.0000004 | -0.0000493 to 0.0000527 | -0.0000362 to 0.0000411 | -0.0001364 to 0.0000889 |
| night/regional_all | reverse-upwind | -0.0000325 | -0.0000895 to 0.0000276 | -0.0000908 to 0.0000219 | -0.0002361 to -0.0000088 |
