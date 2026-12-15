# Kiri | Site frequency corrections and within-site timing

[Design](FOG_HIERARCHY_DESIGN.md) · [Fit and scores](https://github.com/zuizui0223/kiri/actions/runs/49479546198) · [Independent score audit](https://github.com/zuizui0223/kiri/actions/runs/49479794208) · [Numbers](evidence/fog_hierarchy.json)

Do not adopt the neural adjustment. The primary outside-night and extra-night equal-site RMSEs increased from 3.679 to 5.360 and 3.977 to 4.694 percentage points. The spatial intervals for both RMSE gains lie below zero. The direction held after removing each station in turn. Even with more sites improving than worsening in extra night, larger errors dominated. The linear adjustment also increased RMSE on both panels.

Extra daytime RMSE fell from 3.251 to 1.721 points. Removing station 57776099999 reversed the gain (1.105 to 1.413). The full-panel spatial interval includes zero. Its observed day report rate was 40.48%, stack 16.18%, neural 32.55%. Night at that site moved away from 44.19%, from 17.66% to 13.67%.

## Station audit

| Time | Panel | Sites improved | Stack MAE | Neural MAE | Minimum and maximum MSE gain after dropping one site |
|---|---|---:|---:|---:|---|
| day | extra | 36/63 | 0.011450 | 0.009540 | -0.00007754 to 0.00083743 |
| day | outside | 46/99 | 0.010551 | 0.014360 | -0.00183158 to -0.00008156 |
| day | regional | 122/192 | 0.006794 | 0.006822 | -0.00002466 to 0.00000521 |
| night | extra | 31/56 | 0.015320 | 0.017480 | -0.00064042 to -0.00021878 |
| night | outside | 37/87 | 0.017176 | 0.025595 | -0.00154753 to -0.00099908 |
| night | regional | 99/192 | 0.009875 | 0.011032 | -0.00009282 to -0.00007165 |

The shift in log odds was constant within each site to tolerance 1e-7. The correction can change pooled AUC but cannot change the within-site ranking. Site summaries use all available weather slots for the respective panel. This is a retrospective assessment of sampled report frequencies. Unequal coverage and sparse calibration events may affect the targets. No external labels were used for fitting. The prior mixture run and current stack differ by up to 0.04988 in individual probabilities. Archived envelope comparisons are descriptive only. Use same-run comparisons for effect estimates.

Regional is 2020, outside is 2023 and extra is 2024 external geography. Omit removes 98328099999 and 96207099999 in outside and 57776099999 in extra. All panels previously inspected.

## Influential stations

Mean probabilities over available observation slots.

| Time | Station | Fog / n | Physical | Stack | Intercept | Linear | Neural |
|---|---|---:|---:|---:|---:|---:|---:|
| day | 57776099999 | 17/42 | 0.0094829 | 0.1618104 | 0.2089937 | 0.5778760 | 0.3254877 |
| day | 96207099999 | 0/81 | 0.0243882 | 0.0118400 | 0.0161343 | 0.0368356 | 0.0272857 |
| day | 98328099999 | 0/50 | 0.0278296 | 0.0296100 | 0.0400878 | 0.1839837 | 0.0512413 |
| night | 57776099999 | 19/43 | 0.0116371 | 0.1766000 | 0.1561980 | 0.1521298 | 0.1366690 |
| night | 96207099999 | 0/104 | 0.0435499 | 0.1203418 | 0.1056056 | 0.1574663 | 0.1404114 |
| night | 98328099999 | 2/71 | 0.0436307 | 0.1470489 | 0.1295238 | 0.1759972 | 0.2496944 |

## Scores

| Panel | Model | Fog / n | Brier | Site RMSE | AUC | AP |
|---|---|---|---:|---:|---:|---:|
| day/extra_all | physical | 29/3363 | 0.0084352 | 0.0510798 | 0.7718749 | 0.0392234 |
| day/extra_all | stack_contact | 29/3363 | 0.0068849 | 0.0325125 | 0.9306621 | 0.4953404 |
| day/extra_all | intercept | 29/3363 | 0.0067376 | 0.0284863 | 0.9306311 | 0.4936162 |
| day/extra_all | linear | 29/3363 | 0.0062455 | 0.0241278 | 0.9289349 | 0.4930895 |
| day/extra_all | neural | 29/3363 | 0.0061429 | 0.0172108 | 0.9369092 | 0.4981987 |
| day/extra_omit | physical | 12/3321 | 0.0035579 | 0.0114516 | 0.7839478 | 0.0456078 |
| day/extra_omit | stack_contact | 12/3321 | 0.0035834 | 0.0110495 | 0.8401582 | 0.1394634 |
| day/extra_omit | intercept | 12/3321 | 0.0037741 | 0.0143670 | 0.8401330 | 0.1397285 |
| day/extra_omit | linear | 12/3321 | 0.0035806 | 0.0104008 | 0.8360532 | 0.0708178 |
| day/extra_omit | neural | 12/3321 | 0.0037111 | 0.0141290 | 0.8551425 | 0.0701355 |
| day/outside_all | physical | 53/6407 | 0.0079890 | 0.0203995 | 0.7631977 | 0.0580347 |
| day/outside_all | stack_contact | 53/6407 | 0.0081709 | 0.0274383 | 0.8899935 | 0.0863015 |
| day/outside_all | intercept | 53/6407 | 0.0085062 | 0.0318710 | 0.8902667 | 0.0876987 |
| day/outside_all | linear | 53/6407 | 0.0129483 | 0.0688308 | 0.8941329 | 0.0577094 |
| day/outside_all | neural | 53/6407 | 0.0105042 | 0.0497013 | 0.8946942 | 0.0688551 |
| day/outside_omit | physical | 53/6276 | 0.0081296 | 0.0202634 | 0.7678787 | 0.0674392 |
| day/outside_omit | stack_contact | 53/6276 | 0.0083213 | 0.0275300 | 0.8932566 | 0.0889257 |
| day/outside_omit | intercept | 53/6276 | 0.0086471 | 0.0318976 | 0.8935174 | 0.0903078 |
| day/outside_omit | linear | 53/6276 | 0.0126543 | 0.0668760 | 0.9016794 | 0.0674918 |
| day/outside_omit | neural | 53/6276 | 0.0106529 | 0.0498639 | 0.8988475 | 0.0722678 |
| day/regional_all | physical | 63/12985 | 0.0047902 | 0.0112808 | 0.7599400 | 0.0320139 |
| day/regional_all | stack_contact | 63/12985 | 0.0047257 | 0.0103834 | 0.9304631 | 0.0534413 |
| day/regional_all | intercept | 63/12985 | 0.0047943 | 0.0107169 | 0.9303489 | 0.0533488 |
| day/regional_all | linear | 63/12985 | 0.0047139 | 0.0098213 | 0.9294952 | 0.0597054 |
| day/regional_all | neural | 63/12985 | 0.0048208 | 0.0114286 | 0.9357242 | 0.0565082 |
| night/extra_all | physical | 42/2946 | 0.0140067 | 0.0609530 | 0.6382166 | 0.0384720 |
| night/extra_all | stack_contact | 42/2946 | 0.0111257 | 0.0397715 | 0.8801407 | 0.3970541 |
| night/extra_all | intercept | 42/2946 | 0.0113246 | 0.0421753 | 0.8798455 | 0.3892941 |
| night/extra_all | linear | 42/2946 | 0.0116281 | 0.0433279 | 0.8577824 | 0.3371070 |
| night/extra_all | neural | 42/2946 | 0.0123545 | 0.0469405 | 0.8531582 | 0.2376997 |
| night/extra_omit | physical | 23/2903 | 0.0078569 | 0.0204331 | 0.7252717 | 0.0497219 |
| night/extra_omit | stack_contact | 23/2903 | 0.0075549 | 0.0181990 | 0.7918780 | 0.1016654 |
| night/extra_omit | intercept | 23/2903 | 0.0075478 | 0.0180943 | 0.7916667 | 0.1005104 |
| night/extra_omit | linear | 23/2903 | 0.0078115 | 0.0196262 | 0.7521739 | 0.0500520 |
| night/extra_omit | neural | 23/2903 | 0.0083725 | 0.0234517 | 0.7513134 | 0.0426546 |
| night/outside_all | physical | 62/6024 | 0.0101451 | 0.0291347 | 0.7231593 | 0.0421741 |
| night/outside_all | stack_contact | 62/6024 | 0.0118529 | 0.0367925 | 0.8459464 | 0.0609875 |
| night/outside_all | intercept | 62/6024 | 0.0113711 | 0.0347834 | 0.8460979 | 0.0611758 |
| night/outside_all | linear | 62/6024 | 0.0123278 | 0.0389259 | 0.7836351 | 0.0384834 |
| night/outside_all | neural | 62/6024 | 0.0144921 | 0.0536010 | 0.8089432 | 0.0403151 |
| night/outside_omit | physical | 60/5849 | 0.0100386 | 0.0290462 | 0.7239348 | 0.0481917 |
| night/outside_omit | stack_contact | 60/5849 | 0.0103505 | 0.0323867 | 0.8612570 | 0.0904202 |
| night/outside_omit | intercept | 60/5849 | 0.0101453 | 0.0314053 | 0.8614153 | 0.0902653 |
| night/outside_omit | linear | 60/5849 | 0.0101621 | 0.0316554 | 0.7978638 | 0.0727649 |
| night/outside_omit | neural | 60/5849 | 0.0119719 | 0.0461670 | 0.8218806 | 0.0535187 |
| night/regional_all | physical | 144/14823 | 0.0091343 | 0.0139535 | 0.7693488 | 0.1054384 |
| night/regional_all | stack_contact | 144/14823 | 0.0084713 | 0.0125370 | 0.9294731 | 0.2146287 |
| night/regional_all | intercept | 144/14823 | 0.0084823 | 0.0124374 | 0.9297106 | 0.2147068 |
| night/regional_all | linear | 144/14823 | 0.0085616 | 0.0129489 | 0.9257873 | 0.1950067 |
| night/regional_all | neural | 144/14823 | 0.0092386 | 0.0156752 | 0.9206188 | 0.1171101 |

## Paired gains

Positive favors the second model. Separate 95% percentile intervals use 2,000 paired two-degree block or UTC date resamples conditional on fitted predictions. No multiplicity adjustment.

| Panel | Comparison | Brier gain | Spatial | Date | Spatial RMSE gain |
|---|---|---:|---|---|---|
| day/extra_all | physical-neural | 0.0022923 | -0.0005238 to 0.0076657 | 0.0008700 to 0.0037955 | -0.0071413 to 0.0676526 |
| day/extra_all | stack_contact-neural | 0.0007420 | -0.0003555 to 0.0027007 | 0.0000947 to 0.0014479 | -0.0067469 to 0.0344852 |
| day/extra_all | intercept-neural | 0.0005947 | -0.0001220 to 0.0018441 | 0.0001129 to 0.0011027 | -0.0027544 to 0.0249834 |
| day/extra_all | linear-neural | 0.0001027 | -0.0004599 to 0.0007260 | -0.0008435 to 0.0009921 | -0.0083543 to 0.0193432 |
| day/extra_all | stack_contact-linear | 0.0006394 | -0.0001498 to 0.0020635 | -0.0008829 to 0.0022478 | -0.0017157 to 0.0155656 |
| day/extra_omit | physical-neural | -0.0001532 | -0.0006548 to 0.0002667 | -0.0004021 to 0.0001470 | -0.0091012 to 0.0027041 |
| day/extra_omit | stack_contact-neural | -0.0001276 | -0.0004305 to 0.0000912 | -0.0002712 to 0.0000010 | -0.0079191 to 0.0018970 |
| day/extra_omit | intercept-neural | 0.0000630 | -0.0001942 to 0.0003195 | -0.0001725 to 0.0002642 | -0.0036521 to 0.0050998 |
| day/extra_omit | linear-neural | -0.0001304 | -0.0005365 to 0.0001802 | -0.0003085 to 0.0000886 | -0.0101269 to 0.0012559 |
| day/extra_omit | stack_contact-linear | 0.0000028 | -0.0002231 to 0.0001942 | -0.0002797 to 0.0001931 | -0.0023995 to 0.0038005 |
| day/outside_all | physical-neural | -0.0025152 | -0.0082795 to 0.0005042 | -0.0031675 to -0.0018378 | -0.0667264 to 0.0044459 |
| day/outside_all | stack_contact-neural | -0.0023334 | -0.0069712 to 0.0000686 | -0.0028432 to -0.0017754 | -0.0431479 to 0.0028488 |
| day/outside_all | intercept-neural | -0.0019980 | -0.0059633 to 0.0000534 | -0.0024752 to -0.0014861 | -0.0336780 to 0.0027263 |
| day/outside_all | linear-neural | 0.0024441 | -0.0005901 to 0.0079125 | 0.0020070 to 0.0028840 | -0.0039529 to 0.0346469 |
| day/outside_all | stack_contact-linear | -0.0047775 | -0.0144216 to 0.0001300 | -0.0054697 to -0.0040182 | -0.0764867 to 0.0036383 |
| day/outside_omit | physical-neural | -0.0025233 | -0.0082291 to 0.0005778 | -0.0031840 to -0.0018333 | -0.0659458 to 0.0053558 |
| day/outside_omit | stack_contact-neural | -0.0023316 | -0.0068639 to 0.0001302 | -0.0028545 to -0.0017596 | -0.0430192 to 0.0038966 |
| day/outside_omit | intercept-neural | -0.0020058 | -0.0057775 to 0.0001029 | -0.0024905 to -0.0014844 | -0.0338035 to 0.0036606 |
| day/outside_omit | linear-neural | 0.0020014 | -0.0008505 to 0.0072635 | 0.0015950 to 0.0023862 | -0.0063999 to 0.0322783 |
| day/outside_omit | stack_contact-linear | -0.0043330 | -0.0140117 to 0.0002977 | -0.0050348 to -0.0035396 | -0.0748737 to 0.0067524 |
| day/regional_all | physical-neural | -0.0000306 | -0.0003193 to 0.0001439 | -0.0001741 to 0.0001138 | -0.0030826 to 0.0016176 |
| day/regional_all | stack_contact-neural | -0.0000951 | -0.0003876 to 0.0000581 | -0.0001861 to -0.0000056 | -0.0040270 to 0.0005338 |
| day/regional_all | intercept-neural | -0.0000265 | -0.0003366 to 0.0001713 | -0.0001296 to 0.0000789 | -0.0035877 to 0.0013457 |
| day/regional_all | linear-neural | -0.0001069 | -0.0003908 to 0.0000497 | -0.0001901 to -0.0000246 | -0.0043103 to 0.0003997 |
| day/regional_all | stack_contact-linear | 0.0000118 | -0.0000577 to 0.0000929 | -0.0000493 to 0.0000718 | -0.0003163 to 0.0016955 |
| night/extra_all | physical-neural | 0.0016522 | -0.0014150 to 0.0069739 | 0.0003026 to 0.0030894 | -0.0084335 to 0.0290317 |
| night/extra_all | stack_contact-neural | -0.0012287 | -0.0027392 to -0.0001601 | -0.0017308 to -0.0007722 | -0.0124121 to -0.0006165 |
| night/extra_all | intercept-neural | -0.0010298 | -0.0022921 to -0.0001537 | -0.0015063 to -0.0006062 | -0.0109332 to -0.0007975 |
| night/extra_all | linear-neural | -0.0007264 | -0.0018781 to 0.0000137 | -0.0011845 to -0.0003130 | -0.0091507 to 0.0004169 |
| night/extra_all | stack_contact-linear | -0.0005023 | -0.0011648 to -0.0000642 | -0.0008714 to -0.0001990 | -0.0061434 to -0.0002075 |
| night/extra_omit | physical-neural | -0.0005156 | -0.0017399 to 0.0003856 | -0.0011814 to 0.0000949 | -0.0107249 to 0.0046371 |
| night/extra_omit | stack_contact-neural | -0.0008176 | -0.0019652 to -0.0000676 | -0.0013230 to -0.0004186 | -0.0130135 to 0.0000511 |
| night/extra_omit | intercept-neural | -0.0008247 | -0.0019844 to -0.0000680 | -0.0013254 to -0.0004105 | -0.0133285 to -0.0002664 |
| night/extra_omit | linear-neural | -0.0005610 | -0.0016616 to 0.0000882 | -0.0010134 to -0.0001542 | -0.0114718 to 0.0008921 |
| night/extra_omit | stack_contact-linear | -0.0002566 | -0.0005329 to 0.0000042 | -0.0006299 to 0.0000546 | -0.0027965 to 0.0004135 |
| night/outside_all | physical-neural | -0.0043469 | -0.0084945 to -0.0012626 | -0.0056652 to -0.0031702 | -0.0398078 to -0.0096333 |
| night/outside_all | stack_contact-neural | -0.0026391 | -0.0048637 to -0.0009973 | -0.0033041 to -0.0020035 | -0.0289278 to -0.0057562 |
| night/outside_all | intercept-neural | -0.0031210 | -0.0057456 to -0.0011561 | -0.0038472 to -0.0024089 | -0.0317133 to -0.0065960 |
| night/outside_all | linear-neural | -0.0021642 | -0.0040846 to -0.0005693 | -0.0029728 to -0.0013553 | -0.0280751 to -0.0033421 |
| night/outside_all | stack_contact-linear | -0.0004749 | -0.0016292 to 0.0005320 | -0.0010292 to 0.0000367 | -0.0062549 to 0.0030311 |
| night/outside_omit | physical-neural | -0.0019334 | -0.0034531 to -0.0006434 | -0.0029389 to -0.0009568 | -0.0307347 to -0.0059815 |
| night/outside_omit | stack_contact-neural | -0.0016214 | -0.0028090 to -0.0005869 | -0.0022189 to -0.0010686 | -0.0275241 to -0.0036981 |
| night/outside_omit | intercept-neural | -0.0018266 | -0.0030906 to -0.0007287 | -0.0024683 to -0.0012357 | -0.0294360 to -0.0040827 |
| night/outside_omit | linear-neural | -0.0018098 | -0.0033153 to -0.0006285 | -0.0026393 to -0.0010007 | -0.0296780 to -0.0029294 |
| night/outside_omit | stack_contact-linear | 0.0001884 | -0.0003349 to 0.0008536 | -0.0003581 to 0.0006784 | -0.0025837 to 0.0056317 |
| night/regional_all | physical-neural | -0.0001043 | -0.0006489 to 0.0003575 | -0.0005167 to 0.0002135 | -0.0046372 to 0.0008295 |
| night/regional_all | stack_contact-neural | -0.0007673 | -0.0013224 to -0.0002934 | -0.0018286 to -0.0001312 | -0.0060124 to -0.0008880 |
| night/regional_all | intercept-neural | -0.0007563 | -0.0012909 to -0.0003020 | -0.0017643 to -0.0001651 | -0.0059752 to -0.0010136 |
| night/regional_all | linear-neural | -0.0006770 | -0.0012097 to -0.0001888 | -0.0016432 to -0.0001044 | -0.0054543 to -0.0004884 |
| night/regional_all | stack_contact-linear | -0.0000903 | -0.0001968 to 0.0000122 | -0.0001872 to -0.0000017 | -0.0008865 to 0.0000095 |