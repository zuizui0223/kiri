# Kiri | Fixed height switch does not transfer consistently

Keep the offset as a diagnostic. Do not deploy an automatic switch based on offset alone. The direction of the error changes across stations.

[Weighting design](FOG_SMOOTH_DESIGN.md) · [Additional panel design](FOG_EXTRA_DESIGN.md) · [2023/2020 replay](https://github.com/zuizui0223/kiri/actions/runs/49464531277) · [2024 inputs](https://github.com/zuizui0223/kiri/actions/runs/49464591193) · [Spatial check](https://github.com/zuizui0223/kiri/actions/runs/49464793272) · [Influence](https://github.com/zuizui0223/kiri/actions/runs/49465056117) · [Unrounded results](evidence/fog_smooth.json)

## Interpretation

The 2023 outside-night Brier advantage of smooth100 over stack was 0.001672 and shrank to 0.000307 after omitting the two influential stations. Against hard switching the gain was 0.000021 with both date and spatial intervals spanning zero. Prior panels had already informed the 500 m threshold.

Additional 2024 observations came from the global file previously used in other studies. The CNN was refit only on regional data, with the earlier training procedure. The additional panel excludes stations in the assembled previous panels, regional source blocks and locations inside the source region. This tests spatial transfer in the training year. One UTC date overlapped in each regime. Labels were used only for evaluation of the fixed rules. Model weights may differ across refits.

At station 57776099999 (27.3 N, 112.7 E, 1268 m), the lowest level was about 1122 m below the site. At night 19/43 reports indicated fog. Mean stack probability was 17.66%, smooth100 1.20% and physical 1.16%. In daytime 17/42 reports indicated fog and the corresponding predictions were 16.18%, 0.98% and 0.95%. The stack already underpredicted at this station. It was the only additional station triggering hard switching. After excluding the station, nighttime stack and smooth Brier were 0.007555 and 0.007554. Removing all regional file dates instead retained the reversal. The limited station support precludes a general conclusion about very large height mismatches.

## Reading the tables

Archive and refit refer to prior panels. Outside is 2023 and regional is 2020. Without2 excludes 98328099999 and 96207099999. Extra is the 2024 additional panel, no_site drops 57776099999 and no_dates drops dates shared with the regional file. Smooth weights equal expit((offset + 500)/scale), with scales in metres. The global file had 8,213 rows and 7,603 geographically eligible records before terrain and illumination restrictions. Results concern observed station fog, not long-term global immersion.

## Scores

Hard sites have at least one offset below −500 m. Transition sites have an observation between −720 and −280 m. Station RMSE weights stations equally. AP is average precision.

| Panel | Method | Events / observations | Hard sites | Transition sites | Brier | Station RMSE | AUC | AP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| day/archive_outside_all | physical | 53/6407 | 4 | 3 | 0.0079890 | 0.0203995 | 0.7631977 | 0.0580347 |
| day/archive_outside_all | stack_contact | 53/6407 | 4 | 3 | 0.0081709 | 0.0274383 | 0.8899935 | 0.0863015 |
| day/archive_outside_all | hard | 53/6407 | 4 | 3 | 0.0076358 | 0.0180073 | 0.8896253 | 0.1417952 |
| day/archive_outside_all | smooth50 | 53/6407 | 4 | 3 | 0.0076319 | 0.0180824 | 0.8943943 | 0.1435258 |
| day/archive_outside_all | smooth100 | 53/6407 | 4 | 3 | 0.0076323 | 0.0180961 | 0.8946081 | 0.1439201 |
| day/archive_outside_all | smooth200 | 53/6407 | 4 | 3 | 0.0076412 | 0.0181617 | 0.8932035 | 0.1436636 |
| day/archive_outside_without2 | physical | 53/6276 | 2 | 2 | 0.0081296 | 0.0202634 | 0.7678787 | 0.0674392 |
| day/archive_outside_without2 | stack_contact | 53/6276 | 2 | 2 | 0.0083213 | 0.0275300 | 0.8932566 | 0.0889257 |
| day/archive_outside_without2 | hard | 53/6276 | 2 | 2 | 0.0077689 | 0.0177998 | 0.8951743 | 0.1465624 |
| day/archive_outside_without2 | smooth50 | 53/6276 | 2 | 2 | 0.0077650 | 0.0178770 | 0.8995267 | 0.1483295 |
| day/archive_outside_without2 | smooth100 | 53/6276 | 2 | 2 | 0.0077658 | 0.0178966 | 0.8996571 | 0.1487785 |
| day/archive_outside_without2 | smooth200 | 53/6276 | 2 | 2 | 0.0077764 | 0.0179829 | 0.8981108 | 0.1485924 |
| day/archive_regional_all | physical | 63/12985 | 0 | 0 | 0.0047902 | 0.0112808 | 0.7599400 | 0.0320139 |
| day/archive_regional_all | stack_contact | 63/12985 | 0 | 0 | 0.0047257 | 0.0103834 | 0.9304631 | 0.0534413 |
| day/archive_regional_all | hard | 63/12985 | 0 | 0 | 0.0047257 | 0.0103834 | 0.9304631 | 0.0534413 |
| day/archive_regional_all | smooth50 | 63/12985 | 0 | 0 | 0.0047257 | 0.0103834 | 0.9304607 | 0.0534402 |
| day/archive_regional_all | smooth100 | 63/12985 | 0 | 0 | 0.0047250 | 0.0103861 | 0.9303599 | 0.0534725 |
| day/archive_regional_all | smooth200 | 63/12985 | 0 | 0 | 0.0047184 | 0.0104078 | 0.9290321 | 0.0540545 |
| day/refit_outside_all | physical | 53/6407 | 4 | 3 | 0.0079890 | 0.0203995 | 0.7631977 | 0.0580347 |
| day/refit_outside_all | stack_contact | 53/6407 | 4 | 3 | 0.0081709 | 0.0274383 | 0.8899935 | 0.0863015 |
| day/refit_outside_all | hard | 53/6407 | 4 | 3 | 0.0076358 | 0.0180073 | 0.8896253 | 0.1417952 |
| day/refit_outside_all | smooth50 | 53/6407 | 4 | 3 | 0.0076319 | 0.0180824 | 0.8943943 | 0.1435258 |
| day/refit_outside_all | smooth100 | 53/6407 | 4 | 3 | 0.0076323 | 0.0180961 | 0.8946081 | 0.1439201 |
| day/refit_outside_all | smooth200 | 53/6407 | 4 | 3 | 0.0076412 | 0.0181617 | 0.8932035 | 0.1436636 |
| day/refit_outside_without2 | physical | 53/6276 | 2 | 2 | 0.0081296 | 0.0202634 | 0.7678787 | 0.0674392 |
| day/refit_outside_without2 | stack_contact | 53/6276 | 2 | 2 | 0.0083213 | 0.0275300 | 0.8932566 | 0.0889257 |
| day/refit_outside_without2 | hard | 53/6276 | 2 | 2 | 0.0077689 | 0.0177998 | 0.8951743 | 0.1465624 |
| day/refit_outside_without2 | smooth50 | 53/6276 | 2 | 2 | 0.0077650 | 0.0178770 | 0.8995267 | 0.1483295 |
| day/refit_outside_without2 | smooth100 | 53/6276 | 2 | 2 | 0.0077658 | 0.0178966 | 0.8996571 | 0.1487785 |
| day/refit_outside_without2 | smooth200 | 53/6276 | 2 | 2 | 0.0077764 | 0.0179829 | 0.8981108 | 0.1485924 |
| day/refit_regional_all | physical | 63/12985 | 0 | 0 | 0.0047902 | 0.0112808 | 0.7599400 | 0.0320139 |
| day/refit_regional_all | stack_contact | 63/12985 | 0 | 0 | 0.0047257 | 0.0103834 | 0.9304631 | 0.0534413 |
| day/refit_regional_all | hard | 63/12985 | 0 | 0 | 0.0047257 | 0.0103834 | 0.9304631 | 0.0534413 |
| day/refit_regional_all | smooth50 | 63/12985 | 0 | 0 | 0.0047257 | 0.0103834 | 0.9304607 | 0.0534402 |
| day/refit_regional_all | smooth100 | 63/12985 | 0 | 0 | 0.0047250 | 0.0103861 | 0.9303599 | 0.0534725 |
| day/refit_regional_all | smooth200 | 63/12985 | 0 | 0 | 0.0047184 | 0.0104078 | 0.9290321 | 0.0540545 |
| day/extra | physical | 29/3363 | 1 | 1 | 0.0084352 | 0.0510798 | 0.7718749 | 0.0392234 |
| day/extra | stack_contact | 29/3363 | 1 | 1 | 0.0068849 | 0.0325125 | 0.9306621 | 0.4953404 |
| day/extra | hard | 29/3363 | 1 | 1 | 0.0084605 | 0.0509926 | 0.8378721 | 0.0785078 |
| day/extra | smooth50 | 29/3363 | 1 | 1 | 0.0084605 | 0.0509926 | 0.8382496 | 0.0782430 |
| day/extra | smooth100 | 29/3363 | 1 | 1 | 0.0084559 | 0.0509542 | 0.8402457 | 0.0786085 |
| day/extra | smooth200 | 29/3363 | 1 | 1 | 0.0083648 | 0.0501609 | 0.8766833 | 0.0878483 |
| day/no_site | physical | 12/3321 | 0 | 1 | 0.0035579 | 0.0114516 | 0.7839478 | 0.0456078 |
| day/no_site | stack_contact | 12/3321 | 0 | 1 | 0.0035834 | 0.0110495 | 0.8401582 | 0.1394634 |
| day/no_site | hard | 12/3321 | 0 | 1 | 0.0035834 | 0.0110495 | 0.8401582 | 0.1394634 |
| day/no_site | smooth100 | 12/3321 | 0 | 1 | 0.0035826 | 0.0110443 | 0.8398056 | 0.1394689 |
| day/no_dates | physical | 29/3271 | 1 | 1 | 0.0086686 | 0.0523523 | 0.7723308 | 0.0400829 |
| day/no_dates | stack_contact | 29/3271 | 1 | 1 | 0.0070632 | 0.0334511 | 0.9307154 | 0.4981322 |
| day/no_dates | hard | 29/3271 | 1 | 1 | 0.0086850 | 0.0521968 | 0.8379459 | 0.0793103 |
| day/no_dates | smooth100 | 29/3271 | 1 | 1 | 0.0086803 | 0.0521583 | 0.8402434 | 0.0794080 |
| night/archive_outside_all | physical | 62/6024 | 4 | 3 | 0.0101451 | 0.0291347 | 0.7231593 | 0.0421741 |
| night/archive_outside_all | stack_contact | 62/6024 | 4 | 3 | 0.0118047 | 0.0362245 | 0.8463711 | 0.0610072 |
| night/archive_outside_all | hard | 62/6024 | 4 | 3 | 0.0101542 | 0.0297488 | 0.8582988 | 0.0802209 |
| night/archive_outside_all | smooth50 | 62/6024 | 4 | 3 | 0.0100907 | 0.0298210 | 0.8582961 | 0.0870542 |
| night/archive_outside_all | smooth100 | 62/6024 | 4 | 3 | 0.0101330 | 0.0300465 | 0.8576306 | 0.0855677 |
| night/archive_outside_all | smooth200 | 62/6024 | 4 | 3 | 0.0102076 | 0.0303917 | 0.8563429 | 0.0822943 |
| night/archive_outside_without2 | physical | 60/5849 | 2 | 2 | 0.0100386 | 0.0290462 | 0.7239348 | 0.0481917 |
| night/archive_outside_without2 | stack_contact | 60/5849 | 2 | 2 | 0.0102798 | 0.0317885 | 0.8619652 | 0.0934839 |
| night/archive_outside_without2 | hard | 60/5849 | 2 | 2 | 0.0100479 | 0.0296764 | 0.8663845 | 0.0872611 |
| night/archive_outside_without2 | smooth50 | 60/5849 | 2 | 2 | 0.0099759 | 0.0297250 | 0.8663039 | 0.0939973 |
| night/archive_outside_without2 | smooth100 | 60/5849 | 2 | 2 | 0.0099724 | 0.0297664 | 0.8659181 | 0.0948219 |
| night/archive_outside_without2 | smooth200 | 60/5849 | 2 | 2 | 0.0099371 | 0.0296763 | 0.8651753 | 0.0957795 |
| night/archive_regional_all | physical | 144/14823 | 0 | 0 | 0.0091343 | 0.0139535 | 0.7693488 | 0.1054384 |
| night/archive_regional_all | stack_contact | 144/14823 | 0 | 0 | 0.0084702 | 0.0125209 | 0.9291349 | 0.2122877 |
| night/archive_regional_all | hard | 144/14823 | 0 | 0 | 0.0084702 | 0.0125209 | 0.9291349 | 0.2122877 |
| night/archive_regional_all | smooth50 | 144/14823 | 0 | 0 | 0.0084702 | 0.0125209 | 0.9291368 | 0.2122864 |
| night/archive_regional_all | smooth100 | 144/14823 | 0 | 0 | 0.0084688 | 0.0125155 | 0.9291845 | 0.2125045 |
| night/archive_regional_all | smooth200 | 144/14823 | 0 | 0 | 0.0084657 | 0.0124848 | 0.9276115 | 0.2116232 |
| night/refit_outside_all | physical | 62/6024 | 4 | 3 | 0.0101451 | 0.0291347 | 0.7231593 | 0.0421741 |
| night/refit_outside_all | stack_contact | 62/6024 | 4 | 3 | 0.0118529 | 0.0367925 | 0.8459464 | 0.0609875 |
| night/refit_outside_all | hard | 62/6024 | 4 | 3 | 0.0101439 | 0.0297936 | 0.8580147 | 0.0797235 |
| night/refit_outside_all | smooth50 | 62/6024 | 4 | 3 | 0.0100807 | 0.0298999 | 0.8579282 | 0.0870249 |
| night/refit_outside_all | smooth100 | 62/6024 | 4 | 3 | 0.0101249 | 0.0301434 | 0.8570246 | 0.0858136 |
| night/refit_outside_all | smooth200 | 62/6024 | 4 | 3 | 0.0102019 | 0.0305013 | 0.8562590 | 0.0831947 |
| night/refit_outside_without2 | physical | 60/5849 | 2 | 2 | 0.0100386 | 0.0290462 | 0.7239348 | 0.0481917 |
| night/refit_outside_without2 | stack_contact | 60/5849 | 2 | 2 | 0.0103505 | 0.0323867 | 0.8612570 | 0.0904202 |
| night/refit_outside_without2 | hard | 60/5849 | 2 | 2 | 0.0100373 | 0.0297223 | 0.8661081 | 0.0867469 |
| night/refit_outside_without2 | smooth50 | 60/5849 | 2 | 2 | 0.0099655 | 0.0298056 | 0.8659412 | 0.0939415 |
| night/refit_outside_without2 | smooth100 | 60/5849 | 2 | 2 | 0.0099642 | 0.0298629 | 0.8653423 | 0.0946795 |
| night/refit_outside_without2 | smooth200 | 60/5849 | 2 | 2 | 0.0099323 | 0.0297822 | 0.8650256 | 0.0954015 |
| night/refit_regional_all | physical | 144/14823 | 0 | 0 | 0.0091343 | 0.0139535 | 0.7693488 | 0.1054384 |
| night/refit_regional_all | stack_contact | 144/14823 | 0 | 0 | 0.0084713 | 0.0125370 | 0.9294731 | 0.2146287 |
| night/refit_regional_all | hard | 144/14823 | 0 | 0 | 0.0084713 | 0.0125370 | 0.9294731 | 0.2146287 |
| night/refit_regional_all | smooth50 | 144/14823 | 0 | 0 | 0.0084713 | 0.0125369 | 0.9294760 | 0.2146342 |
| night/refit_regional_all | smooth100 | 144/14823 | 0 | 0 | 0.0084699 | 0.0125315 | 0.9294878 | 0.2149284 |
| night/refit_regional_all | smooth200 | 144/14823 | 0 | 0 | 0.0084668 | 0.0125001 | 0.9279962 | 0.2121624 |
| night/extra | physical | 42/2946 | 1 | 0 | 0.0140067 | 0.0609530 | 0.6382166 | 0.0384720 |
| night/extra | stack_contact | 42/2946 | 1 | 0 | 0.0111257 | 0.0397715 | 0.8801407 | 0.3970541 |
| night/extra | hard | 42/2946 | 1 | 0 | 0.0137091 | 0.0602537 | 0.8107536 | 0.0867905 |
| night/extra | smooth50 | 42/2946 | 1 | 0 | 0.0137091 | 0.0602536 | 0.8113276 | 0.0844840 |
| night/extra | smooth100 | 42/2946 | 1 | 0 | 0.0137009 | 0.0602087 | 0.8125656 | 0.0852563 |
| night/extra | smooth200 | 42/2946 | 1 | 0 | 0.0135496 | 0.0593337 | 0.8385724 | 0.1043464 |
| night/no_site | physical | 23/2903 | 0 | 0 | 0.0078569 | 0.0204331 | 0.7252717 | 0.0497219 |
| night/no_site | stack_contact | 23/2903 | 0 | 0 | 0.0075549 | 0.0181990 | 0.7918780 | 0.1016654 |
| night/no_site | hard | 23/2903 | 0 | 0 | 0.0075549 | 0.0181990 | 0.7918780 | 0.1016654 |
| night/no_site | smooth100 | 23/2903 | 0 | 0 | 0.0075537 | 0.0181878 | 0.7911836 | 0.1016534 |
| night/no_dates | physical | 39/2867 | 1 | 0 | 0.0134629 | 0.0598319 | 0.6141969 | 0.0323832 |
| night/no_dates | stack_contact | 39/2867 | 1 | 0 | 0.0107164 | 0.0393594 | 0.8742339 | 0.3844329 |
| night/no_dates | hard | 39/2867 | 1 | 0 | 0.0131103 | 0.0589642 | 0.8012367 | 0.0837314 |
| night/no_dates | smooth100 | 39/2867 | 1 | 0 | 0.0131029 | 0.0589216 | 0.8031589 | 0.0818161 |

## Paired gains

Positive favors smooth100. Intervals are 95% percentiles of 2,000 paired resamples by two-degree block or UTC date. Scores held fixed, no adjustment for multiple tests.

| Panel | Comparison | Brier gain | Block interval | Date interval | Block RMSE gain interval |
|---|---|---:|---|---|---|
| day/archive_outside_all | physical-smooth100 | 0.0003568 | 0.0000419 to 0.0007744 | 0.0000678 to 0.0006978 | 0.0001110 to 0.0046230 |
| day/archive_outside_all | stack_contact-smooth100 | 0.0005386 | -0.0000264 to 0.0017409 | 0.0004142 to 0.0006615 | -0.0002868 to 0.0256827 |
| day/archive_outside_all | hard-smooth100 | 0.0000035 | -0.0000036 to 0.0000136 | -0.0000135 to 0.0000177 | -0.0002220 to 0.0000223 |
| day/archive_outside_without2 | physical-smooth100 | 0.0003638 | 0.0000264 to 0.0008206 | 0.0000689 to 0.0007121 | 0.0001523 to 0.0047697 |
| day/archive_outside_without2 | stack_contact-smooth100 | 0.0005555 | -0.0000128 to 0.0017920 | 0.0004291 to 0.0006814 | -0.0000148 to 0.0249715 |
| day/archive_outside_without2 | hard-smooth100 | 0.0000031 | -0.0000041 to 0.0000134 | -0.0000143 to 0.0000176 | -0.0002341 to 0.0000040 |
| day/archive_regional_all | physical-smooth100 | 0.0000653 | -0.0000140 to 0.0001458 | -0.0000330 to 0.0001613 | 0.0003017 to 0.0015054 |
| day/archive_regional_all | stack_contact-smooth100 | 0.0000007 | 0.0000001 to 0.0000013 | 0.0000000 to 0.0000015 | -0.0000082 to 0.0000031 |
| day/archive_regional_all | hard-smooth100 | 0.0000007 | 0.0000001 to 0.0000013 | 0.0000000 to 0.0000015 | -0.0000082 to 0.0000031 |
| day/refit_outside_all | physical-smooth100 | 0.0003568 | 0.0000419 to 0.0007744 | 0.0000678 to 0.0006978 | 0.0001110 to 0.0046230 |
| day/refit_outside_all | stack_contact-smooth100 | 0.0005386 | -0.0000264 to 0.0017409 | 0.0004142 to 0.0006615 | -0.0002868 to 0.0256827 |
| day/refit_outside_all | hard-smooth100 | 0.0000035 | -0.0000036 to 0.0000136 | -0.0000135 to 0.0000177 | -0.0002220 to 0.0000223 |
| day/refit_outside_without2 | physical-smooth100 | 0.0003638 | 0.0000264 to 0.0008206 | 0.0000689 to 0.0007121 | 0.0001523 to 0.0047697 |
| day/refit_outside_without2 | stack_contact-smooth100 | 0.0005555 | -0.0000128 to 0.0017920 | 0.0004291 to 0.0006814 | -0.0000148 to 0.0249715 |
| day/refit_outside_without2 | hard-smooth100 | 0.0000031 | -0.0000041 to 0.0000134 | -0.0000143 to 0.0000176 | -0.0002341 to 0.0000040 |
| day/refit_regional_all | physical-smooth100 | 0.0000653 | -0.0000140 to 0.0001458 | -0.0000330 to 0.0001613 | 0.0003017 to 0.0015054 |
| day/refit_regional_all | stack_contact-smooth100 | 0.0000007 | 0.0000001 to 0.0000013 | 0.0000000 to 0.0000015 | -0.0000082 to 0.0000031 |
| day/refit_regional_all | hard-smooth100 | 0.0000007 | 0.0000001 to 0.0000013 | 0.0000000 to 0.0000015 | -0.0000082 to 0.0000031 |
| day/extra | physical-smooth100 | -0.0000207 | -0.0002775 to 0.0003222 | -0.0002663 to 0.0003311 | -0.0021081 to 0.0031227 |
| day/extra | stack_contact-smooth100 | -0.0015710 | -0.0049887 to 0.0000022 | -0.0024154 to -0.0007954 | -0.0334082 to 0.0000179 |
| day/extra | hard-smooth100 | 0.0000046 | -0.0000007 to 0.0000132 | 0.0000017 to 0.0000070 | -0.0000081 to 0.0000679 |
| day/no_site | physical-smooth100 | -0.0000248 | -0.0002897 to 0.0003216 | -0.0002742 to 0.0003300 | -0.0028746 to 0.0040098 |
| day/no_site | stack_contact-smooth100 | 0.0000008 | -0.0000013 to 0.0000028 | -0.0000013 to 0.0000023 | -0.0000144 to 0.0000222 |
| day/no_site | hard-smooth100 | 0.0000008 | -0.0000013 to 0.0000028 | -0.0000013 to 0.0000023 | -0.0000144 to 0.0000222 |
| day/no_dates | physical-smooth100 | -0.0000117 | -0.0002630 to 0.0003375 | -0.0002630 to 0.0003683 | -0.0018079 to 0.0033609 |
| day/no_dates | stack_contact-smooth100 | -0.0016171 | -0.0051418 to 0.0000023 | -0.0025110 to -0.0008056 | -0.0338330 to 0.0000167 |
| day/no_dates | hard-smooth100 | 0.0000047 | -0.0000008 to 0.0000135 | 0.0000018 to 0.0000072 | -0.0000092 to 0.0000685 |
| night/archive_outside_all | physical-smooth100 | 0.0000121 | -0.0004690 to 0.0005056 | -0.0004360 to 0.0004444 | -0.0028244 to 0.0025084 |
| night/archive_outside_all | stack_contact-smooth100 | 0.0016717 | 0.0001263 to 0.0037402 | 0.0011197 to 0.0023518 | 0.0008678 to 0.0136690 |
| night/archive_outside_all | hard-smooth100 | 0.0000212 | -0.0001132 to 0.0002051 | -0.0001859 to 0.0002858 | -0.0008932 to 0.0000083 |
| night/archive_outside_without2 | physical-smooth100 | 0.0000662 | -0.0004241 to 0.0006005 | -0.0003969 to 0.0005187 | -0.0027075 to 0.0030351 |
| night/archive_outside_without2 | stack_contact-smooth100 | 0.0003074 | 0.0000026 to 0.0007935 | -0.0000464 to 0.0006314 | 0.0000003 to 0.0058673 |
| night/archive_outside_without2 | hard-smooth100 | 0.0000755 | 0.0000009 to 0.0002283 | -0.0001439 to 0.0003537 | -0.0004060 to 0.0000164 |
| night/archive_regional_all | physical-smooth100 | 0.0006655 | 0.0002833 to 0.0010851 | 0.0001748 to 0.0014011 | 0.0005346 to 0.0026336 |
| night/archive_regional_all | stack_contact-smooth100 | 0.0000014 | -0.0000014 to 0.0000044 | -0.0000009 to 0.0000037 | -0.0000028 to 0.0000144 |
| night/archive_regional_all | hard-smooth100 | 0.0000014 | -0.0000014 to 0.0000044 | -0.0000009 to 0.0000037 | -0.0000028 to 0.0000144 |
| night/refit_outside_all | physical-smooth100 | 0.0000202 | -0.0004397 to 0.0005078 | -0.0004293 to 0.0004608 | -0.0029585 to 0.0024618 |
| night/refit_outside_all | stack_contact-smooth100 | 0.0017280 | 0.0001578 to 0.0038117 | 0.0011646 to 0.0024178 | 0.0010941 to 0.0144108 |
| night/refit_outside_all | hard-smooth100 | 0.0000190 | -0.0001125 to 0.0001976 | -0.0002080 to 0.0003067 | -0.0010441 to 0.0000079 |
| night/refit_outside_without2 | physical-smooth100 | 0.0000744 | -0.0004063 to 0.0006000 | -0.0003865 to 0.0005301 | -0.0028538 to 0.0030166 |
| night/refit_outside_without2 | stack_contact-smooth100 | 0.0003863 | 0.0000027 to 0.0009994 | -0.0000001 to 0.0007429 | 0.0000002 to 0.0071418 |
| night/refit_outside_without2 | hard-smooth100 | 0.0000731 | 0.0000010 to 0.0002206 | -0.0001652 to 0.0003745 | -0.0006120 to 0.0000161 |
| night/refit_regional_all | physical-smooth100 | 0.0006645 | 0.0002801 to 0.0010846 | 0.0001749 to 0.0013999 | 0.0004940 to 0.0026301 |
| night/refit_regional_all | stack_contact-smooth100 | 0.0000014 | -0.0000015 to 0.0000044 | -0.0000009 to 0.0000037 | -0.0000026 to 0.0000141 |
| night/refit_regional_all | hard-smooth100 | 0.0000014 | -0.0000015 to 0.0000044 | -0.0000009 to 0.0000037 | -0.0000026 to 0.0000141 |
| night/extra | physical-smooth100 | 0.0003058 | -0.0001762 to 0.0007111 | -0.0001389 to 0.0008025 | -0.0001188 to 0.0050098 |
| night/extra | stack_contact-smooth100 | -0.0025752 | -0.0086790 to 0.0000033 | -0.0040160 to -0.0011637 | -0.0381700 to 0.0000232 |
| night/extra | hard-smooth100 | 0.0000082 | -0.0000005 to 0.0000253 | 0.0000013 to 0.0000145 | -0.0000032 to 0.0000791 |
| night/no_site | physical-smooth100 | 0.0003032 | -0.0001404 to 0.0006975 | -0.0001479 to 0.0008092 | -0.0004401 to 0.0059753 |
| night/no_site | stack_contact-smooth100 | 0.0000012 | -0.0000009 to 0.0000043 | -0.0000044 to 0.0000059 | -0.0000086 to 0.0000273 |
| night/no_site | hard-smooth100 | 0.0000012 | -0.0000009 to 0.0000043 | -0.0000044 to 0.0000059 | -0.0000086 to 0.0000273 |
| night/no_dates | physical-smooth100 | 0.0003600 | -0.0000346 to 0.0007432 | -0.0000925 to 0.0008658 | 0.0001653 to 0.0052611 |
| night/no_dates | stack_contact-smooth100 | -0.0023865 | -0.0080971 to 0.0000029 | -0.0039017 to -0.0010693 | -0.0365629 to 0.0000220 |
| night/no_dates | hard-smooth100 | 0.0000074 | -0.0000007 to 0.0000235 | 0.0000007 to 0.0000140 | -0.0000039 to 0.0000769 |
