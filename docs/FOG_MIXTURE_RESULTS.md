# Kiri | Limits of condition-dependent mixing

[Protocol](FOG_MIXTURE_DESIGN.md) · [Fit and predictions](https://github.com/zuizui0223/kiri/actions/runs/49478674944) · [Bounds](https://github.com/zuizui0223/kiri/actions/runs/49478935591) · [Full results](evidence/fog_mixture.json)

Do not deploy the adaptive gate. Nighttime Brier increased on both outside panels relative to the same-run stack and the constant learned gate. Block intervals for both Brier contrasts include zero. Daytime extra Brier fell 14.36% versus stack but the difference versus constant is spatially uncertain and upwind alone scored better. Removing 57776099999 reduces the gain over stack from 0.000978 to 0.000175 with both intervals spanning zero.

## Feasibility check

For any nonnegative weights summing to one at each time, average station probability must fall between the means of the per-time minimum and maximum expert probabilities. Project each observed station frequency onto that interval. Its squared distance is a lower bound on sample squared error, even with perfect hindsight. Fraction is the sum of these distances squared divided by adaptive station SSE. These bounds apply only to the current three experts and observed sample frequencies. They include sampling noise. They do not estimate irreducible population error.

| Regime | Panel | Adaptive RMSE | Minimum possible RMSE | Minimum remaining MSE share |
|---|---|---:|---:|---:|
| night | extra | 0.046494 | 0.038911 | 70.0% |
| night | outside | 0.037060 | 0.031594 | 72.7% |
| night | regional | 0.012394 | 0.010668 | 74.1% |
| day | extra | 0.021763 | 0.011417 | 27.5% |
| day | outside | 0.028950 | 0.022087 | 58.2% |
| day | regional | 0.009874 | 0.008256 | 69.9% |

At night station 57776099999 had 19/43 reports while even the upper bound was 17.68%. For 98328099999 and 96207099999 the lower bounds were 12.23% and 8.56%, exceeding observed rates 2.82% and 0%. Any improvement beyond these limits requires different expert outputs or a calibration step outside their convex hull.

Regional is 2020, outside is 2023, extra is 2024 beyond the regional source blocks. Omit excludes the named stations in their respective panels. Predictions are refitted within this run and may differ from previous runs. These 46,548 station observations were previously inspected. Mean weights are predictive mixing coefficients, not estimated physical mechanism frequencies.

## Influential stations

Predicted probabilities and mean adaptive weights in upwind, calm and cloud order.

| Time | Station | Fog / n | Stack | Upwind | Calm | Cloud | Constant | Adaptive | wu | ws | wc |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| day | 57776099999 | 17/42 | 0.1700402 | 0.2923584 | 0.2038968 | 0.1271223 | 0.2078135 | 0.2496140 | 0.5737955 | 0.1351543 | 0.2910502 |
| day | 96207099999 | 0/81 | 0.0124889 | 0.0138213 | 0.0140923 | 0.0096914 | 0.0123391 | 0.0118531 | 0.3250688 | 0.1939224 | 0.4810089 |
| day | 98328099999 | 0/50 | 0.0311713 | 0.0258912 | 0.0723467 | 0.0241136 | 0.0370328 | 0.0277202 | 0.2599662 | 0.1246479 | 0.6153859 |
| night | 57776099999 | 19/43 | 0.1669911 | 0.0928568 | 0.1662902 | 0.1429767 | 0.1361486 | 0.1210868 | 0.5354208 | 0.2225322 | 0.2420471 |
| night | 96207099999 | 0/104 | 0.1213627 | 0.0875745 | 0.1182625 | 0.1117459 | 0.1065331 | 0.1128139 | 0.3130001 | 0.4883937 | 0.1986063 |
| night | 98328099999 | 2/71 | 0.1445325 | 0.1406824 | 0.1791774 | 0.1307310 | 0.1536432 | 0.1636558 | 0.3860280 | 0.4731470 | 0.1408250 |

## Scores

| Panel | Model | Fog / n | Brier | Site RMSE | AUC | AP |
|---|---|---|---:|---:|---:|---:|
| day/extra_all | physical | 29/3363 | 0.0084352 | 0.0510798 | 0.7718749 | 0.0392234 |
| day/extra_all | stack_contact | 29/3363 | 0.0068128 | 0.0314907 | 0.9302381 | 0.5064484 |
| day/extra_all | upwind | 29/3363 | 0.0056348 | 0.0180765 | 0.9289246 | 0.5715021 |
| day/extra_all | calm | 29/3363 | 0.0068910 | 0.0273331 | 0.9255632 | 0.3738296 |
| day/extra_all | cloud | 29/3363 | 0.0073599 | 0.0363565 | 0.9204538 | 0.3062541 |
| day/extra_all | equal | 29/3363 | 0.0064089 | 0.0265800 | 0.9286453 | 0.5477185 |
| day/extra_all | rule | 29/3363 | 0.0057741 | 0.0177433 | 0.9266802 | 0.5688204 |
| day/extra_all | constant | 29/3363 | 0.0063734 | 0.0265867 | 0.9290073 | 0.5692622 |
| day/extra_all | adaptive | 29/3363 | 0.0058346 | 0.0217634 | 0.9274455 | 0.5796912 |
| day/extra_omit | physical | 12/3321 | 0.0035579 | 0.0114516 | 0.7839478 | 0.0456078 |
| day/extra_omit | stack_contact | 12/3321 | 0.0035724 | 0.0109106 | 0.8387982 | 0.1401449 |
| day/extra_omit | upwind | 12/3321 | 0.0034132 | 0.0113246 | 0.8360532 | 0.1977321 |
| day/extra_omit | calm | 12/3321 | 0.0036293 | 0.0104111 | 0.8300846 | 0.1093083 |
| day/extra_omit | cloud | 12/3321 | 0.0035301 | 0.0099915 | 0.8239649 | 0.1478444 |
| day/extra_omit | equal | 12/3321 | 0.0034598 | 0.0095985 | 0.8344162 | 0.1887720 |
| day/extra_omit | rule | 12/3321 | 0.0035535 | 0.0099491 | 0.8292787 | 0.1573513 |
| day/extra_omit | constant | 12/3321 | 0.0034482 | 0.0096244 | 0.8350962 | 0.1899568 |
| day/extra_omit | adaptive | 12/3321 | 0.0033972 | 0.0096460 | 0.8316712 | 0.1901952 |
| day/outside_all | physical | 53/6407 | 0.0079890 | 0.0203995 | 0.7631977 | 0.0580347 |
| day/outside_all | stack_contact | 53/6407 | 0.0082273 | 0.0282753 | 0.8902637 | 0.0857680 |
| day/outside_all | upwind | 53/6407 | 0.0084162 | 0.0289691 | 0.8890730 | 0.1046195 |
| day/outside_all | calm | 53/6407 | 0.0086161 | 0.0313305 | 0.8979309 | 0.0629357 |
| day/outside_all | cloud | 53/6407 | 0.0083075 | 0.0283729 | 0.8929066 | 0.0913047 |
| day/outside_all | equal | 53/6407 | 0.0082735 | 0.0290440 | 0.8954544 | 0.0949531 |
| day/outside_all | rule | 53/6407 | 0.0083194 | 0.0286622 | 0.8979992 | 0.1014837 |
| day/outside_all | constant | 53/6407 | 0.0082562 | 0.0288332 | 0.8947595 | 0.0965803 |
| day/outside_all | adaptive | 53/6407 | 0.0082976 | 0.0289501 | 0.8925532 | 0.1035588 |
| day/outside_omit | physical | 53/6276 | 0.0081296 | 0.0202634 | 0.7678787 | 0.0674392 |
| day/outside_omit | stack_contact | 53/6276 | 0.0083768 | 0.0283611 | 0.8936204 | 0.0885489 |
| day/outside_omit | upwind | 53/6276 | 0.0085750 | 0.0291142 | 0.8927139 | 0.1069432 |
| day/outside_omit | calm | 53/6276 | 0.0086950 | 0.0307544 | 0.9027739 | 0.0688021 |
| day/outside_omit | cloud | 53/6276 | 0.0084628 | 0.0285422 | 0.8959005 | 0.0939489 |
| day/outside_omit | equal | 53/6276 | 0.0084119 | 0.0290203 | 0.8992599 | 0.0984417 |
| day/outside_omit | rule | 53/6276 | 0.0084678 | 0.0287231 | 0.9013186 | 0.1042225 |
| day/outside_omit | constant | 53/6276 | 0.0083996 | 0.0288581 | 0.8984443 | 0.0998629 |
| day/outside_omit | adaptive | 53/6276 | 0.0084518 | 0.0290864 | 0.8959460 | 0.1060910 |
| day/regional_all | physical | 63/12985 | 0.0047902 | 0.0112808 | 0.7599400 | 0.0320139 |
| day/regional_all | stack_contact | 63/12985 | 0.0047276 | 0.0103749 | 0.9304472 | 0.0534335 |
| day/regional_all | upwind | 63/12985 | 0.0046971 | 0.0098406 | 0.9333621 | 0.0605006 |
| day/regional_all | calm | 63/12985 | 0.0046559 | 0.0103729 | 0.9379390 | 0.0748216 |
| day/regional_all | cloud | 63/12985 | 0.0047357 | 0.0101299 | 0.9344824 | 0.0552905 |
| day/regional_all | equal | 63/12985 | 0.0046654 | 0.0100358 | 0.9378333 | 0.0667392 |
| day/regional_all | rule | 63/12985 | 0.0046890 | 0.0098890 | 0.9364195 | 0.0648109 |
| day/regional_all | constant | 63/12985 | 0.0046719 | 0.0100111 | 0.9375103 | 0.0652599 |
| day/regional_all | adaptive | 63/12985 | 0.0046934 | 0.0098738 | 0.9359220 | 0.0613191 |
| night/extra_all | physical | 42/2946 | 0.0140067 | 0.0609530 | 0.6382166 | 0.0384720 |
| night/extra_all | stack_contact | 42/2946 | 0.0112234 | 0.0409088 | 0.8797226 | 0.3852619 |
| night/extra_all | upwind | 42/2946 | 0.0122865 | 0.0501044 | 0.8650302 | 0.2733398 |
| night/extra_all | calm | 42/2946 | 0.0112134 | 0.0411933 | 0.8719664 | 0.4013116 |
| night/extra_all | cloud | 42/2946 | 0.0115057 | 0.0436546 | 0.8935704 | 0.3724777 |
| night/extra_all | equal | 42/2946 | 0.0115981 | 0.0449150 | 0.8825758 | 0.3658560 |
| night/extra_all | rule | 42/2946 | 0.0121413 | 0.0488740 | 0.8794438 | 0.2801689 |
| night/extra_all | constant | 42/2946 | 0.0115696 | 0.0446801 | 0.8810590 | 0.3698607 |
| night/extra_all | adaptive | 42/2946 | 0.0117845 | 0.0464943 | 0.8803621 | 0.3394711 |
| night/extra_omit | physical | 23/2903 | 0.0078569 | 0.0204331 | 0.7252717 | 0.0497219 |
| night/extra_omit | stack_contact | 23/2903 | 0.0075493 | 0.0181733 | 0.7915912 | 0.0997472 |
| night/extra_omit | upwind | 23/2903 | 0.0075793 | 0.0184792 | 0.7867452 | 0.0958697 |
| night/extra_omit | calm | 23/2903 | 0.0075625 | 0.0186288 | 0.7822615 | 0.1005739 |
| night/extra_omit | cloud | 23/2903 | 0.0075098 | 0.0177809 | 0.8170139 | 0.1235840 |
| night/extra_omit | equal | 23/2903 | 0.0075141 | 0.0182007 | 0.8006039 | 0.1059026 |
| night/extra_omit | rule | 23/2903 | 0.0075386 | 0.0181741 | 0.8054499 | 0.1062234 |
| night/extra_omit | constant | 23/2903 | 0.0075186 | 0.0182575 | 0.7982337 | 0.1043617 |
| night/extra_omit | adaptive | 23/2903 | 0.0074993 | 0.0181713 | 0.7987470 | 0.1093889 |
| night/outside_all | physical | 62/6024 | 0.0101451 | 0.0291347 | 0.7231593 | 0.0421741 |
| night/outside_all | stack_contact | 62/6024 | 0.0118047 | 0.0362245 | 0.8463711 | 0.0610072 |
| night/outside_all | upwind | 62/6024 | 0.0114359 | 0.0340476 | 0.8498880 | 0.0603693 |
| night/outside_all | calm | 62/6024 | 0.0122510 | 0.0391673 | 0.8394996 | 0.0548409 |
| night/outside_all | cloud | 62/6024 | 0.0116919 | 0.0349525 | 0.8570516 | 0.0676340 |
| night/outside_all | equal | 62/6024 | 0.0116763 | 0.0358024 | 0.8503533 | 0.0610132 |
| night/outside_all | rule | 62/6024 | 0.0116864 | 0.0355237 | 0.8532263 | 0.0643728 |
| night/outside_all | constant | 62/6024 | 0.0117198 | 0.0361149 | 0.8492252 | 0.0602970 |
| night/outside_all | adaptive | 62/6024 | 0.0119519 | 0.0370602 | 0.8492955 | 0.0597402 |
| night/outside_omit | physical | 60/5849 | 0.0100386 | 0.0290462 | 0.7239348 | 0.0481917 |
| night/outside_omit | stack_contact | 60/5849 | 0.0102798 | 0.0317885 | 0.8619652 | 0.0934839 |
| night/outside_omit | upwind | 60/5849 | 0.0102101 | 0.0307791 | 0.8640899 | 0.0901129 |
| night/outside_omit | calm | 60/5849 | 0.0104816 | 0.0337246 | 0.8533541 | 0.0814995 |
| night/outside_omit | cloud | 60/5849 | 0.0101559 | 0.0313012 | 0.8733633 | 0.1015141 |
| night/outside_omit | equal | 60/5849 | 0.0101921 | 0.0317009 | 0.8651379 | 0.0914960 |
| night/outside_omit | rule | 60/5849 | 0.0101539 | 0.0314425 | 0.8678759 | 0.0997025 |
| night/outside_omit | constant | 60/5849 | 0.0102156 | 0.0318784 | 0.8638539 | 0.0938358 |
| night/outside_omit | adaptive | 60/5849 | 0.0102860 | 0.0322503 | 0.8642627 | 0.0908983 |
| night/regional_all | physical | 144/14823 | 0.0091343 | 0.0139535 | 0.7693488 | 0.1054384 |
| night/regional_all | stack_contact | 144/14823 | 0.0084702 | 0.0125209 | 0.9291349 | 0.2122877 |
| night/regional_all | upwind | 144/14823 | 0.0084478 | 0.0124845 | 0.9299945 | 0.2180328 |
| night/regional_all | calm | 144/14823 | 0.0084645 | 0.0124232 | 0.9298015 | 0.2024628 |
| night/regional_all | cloud | 144/14823 | 0.0084500 | 0.0124159 | 0.9308200 | 0.2120589 |
| night/regional_all | equal | 144/14823 | 0.0084196 | 0.0123915 | 0.9313570 | 0.2111061 |
| night/regional_all | rule | 144/14823 | 0.0084412 | 0.0124153 | 0.9314104 | 0.2085189 |
| night/regional_all | constant | 144/14823 | 0.0084218 | 0.0123926 | 0.9312377 | 0.2111148 |
| night/regional_all | adaptive | 144/14823 | 0.0084386 | 0.0123937 | 0.9312316 | 0.2062113 |

## Paired gains

Positive favors adaptive. Separate 95% percentile intervals use 2,000 paired two-degree block or UTC date resamples conditional on fitted predictions. No multiplicity adjustment.

| Panel | Comparison | Brier gain | Spatial | Date | Spatial RMSE gain |
|---|---|---:|---|---|---|
| day/extra_all | physical-adaptive | 0.0026005 | -0.0001777 to 0.0081187 | 0.0011917 to 0.0040952 | -0.0008116 to 0.0528411 |
| day/extra_all | stack_contact-adaptive | 0.0009781 | 0.0000088 to 0.0028960 | 0.0003218 to 0.0016582 | 0.0000648 to 0.0175549 |
| day/extra_all | equal-adaptive | 0.0005743 | -0.0000211 to 0.0017740 | 0.0001606 to 0.0010132 | -0.0002383 to 0.0090684 |
| day/extra_all | constant-adaptive | 0.0005388 | -0.0000171 to 0.0016730 | 0.0001654 to 0.0009347 | -0.0001236 to 0.0090704 |
| day/extra_all | rule-adaptive | -0.0000605 | -0.0006097 to 0.0003161 | -0.0003237 to 0.0002325 | -0.0080501 to 0.0004880 |
| day/extra_omit | physical-adaptive | 0.0001607 | -0.0002313 to 0.0008205 | -0.0002387 to 0.0008456 | -0.0016713 to 0.0052341 |
| day/extra_omit | stack_contact-adaptive | 0.0001752 | -0.0000216 to 0.0005164 | -0.0000362 to 0.0005383 | -0.0005246 to 0.0027842 |
| day/extra_omit | equal-adaptive | 0.0000626 | -0.0000274 to 0.0002276 | -0.0000383 to 0.0002437 | -0.0002890 to 0.0002217 |
| day/extra_omit | constant-adaptive | 0.0000510 | -0.0000229 to 0.0001885 | -0.0000309 to 0.0001978 | -0.0001523 to 0.0001204 |
| day/extra_omit | rule-adaptive | 0.0001563 | 0.0000247 to 0.0003864 | 0.0000257 to 0.0003796 | 0.0000393 to 0.0005436 |
| day/outside_all | physical-adaptive | -0.0003086 | -0.0019170 to 0.0007346 | -0.0007541 to 0.0002594 | -0.0258580 to 0.0031102 |
| day/outside_all | stack_contact-adaptive | -0.0000703 | -0.0003483 to 0.0001823 | -0.0002919 to 0.0001976 | -0.0021627 to 0.0004213 |
| day/outside_all | equal-adaptive | -0.0000242 | -0.0001855 to 0.0001087 | -0.0001273 to 0.0000805 | -0.0011863 to 0.0007376 |
| day/outside_all | constant-adaptive | -0.0000414 | -0.0001818 to 0.0000728 | -0.0001321 to 0.0000500 | -0.0010952 to 0.0003385 |
| day/outside_all | rule-adaptive | 0.0000218 | -0.0000745 to 0.0001279 | -0.0000904 to 0.0001479 | -0.0012648 to 0.0002389 |
| day/outside_omit | physical-adaptive | -0.0003222 | -0.0019285 to 0.0007893 | -0.0007754 to 0.0002527 | -0.0258452 to 0.0030481 |
| day/outside_omit | stack_contact-adaptive | -0.0000750 | -0.0003630 to 0.0002187 | -0.0003019 to 0.0001987 | -0.0022036 to 0.0003585 |
| day/outside_omit | equal-adaptive | -0.0000399 | -0.0001988 to 0.0000953 | -0.0001444 to 0.0000670 | -0.0014797 to 0.0005429 |
| day/outside_omit | constant-adaptive | -0.0000522 | -0.0002022 to 0.0000674 | -0.0001442 to 0.0000403 | -0.0013024 to 0.0001962 |
| day/outside_omit | rule-adaptive | 0.0000160 | -0.0000830 to 0.0001293 | -0.0000987 to 0.0001446 | -0.0013395 to 0.0001343 |
| day/regional_all | physical-adaptive | 0.0000969 | 0.0000253 to 0.0001761 | 0.0000038 to 0.0001889 | 0.0005888 to 0.0022600 |
| day/regional_all | stack_contact-adaptive | 0.0000343 | -0.0000142 to 0.0000909 | 0.0000025 to 0.0000715 | 0.0000789 to 0.0009914 |
| day/regional_all | equal-adaptive | -0.0000280 | -0.0000735 to 0.0000056 | -0.0000488 to -0.0000080 | 0.0000616 to 0.0002745 |
| day/regional_all | constant-adaptive | -0.0000214 | -0.0000560 to 0.0000051 | -0.0000389 to -0.0000040 | 0.0000451 to 0.0002364 |
| day/regional_all | rule-adaptive | -0.0000043 | -0.0000436 to 0.0000267 | -0.0000382 to 0.0000266 | -0.0001238 to 0.0001589 |
| night/extra_all | physical-adaptive | 0.0022222 | -0.0000202 to 0.0066579 | 0.0011426 to 0.0034388 | 0.0003002 to 0.0260460 |
| night/extra_all | stack_contact-adaptive | -0.0005611 | -0.0020223 to 0.0001555 | -0.0009369 to -0.0001849 | -0.0105786 to 0.0005796 |
| night/extra_all | equal-adaptive | -0.0001864 | -0.0006745 to 0.0000777 | -0.0003258 to -0.0000543 | -0.0029911 to 0.0002140 |
| night/extra_all | constant-adaptive | -0.0002149 | -0.0007814 to 0.0000707 | -0.0003736 to -0.0000751 | -0.0034696 to 0.0002192 |
| night/extra_all | rule-adaptive | 0.0003568 | -0.0000572 to 0.0011298 | 0.0001148 to 0.0006098 | -0.0004164 to 0.0045129 |
| night/extra_omit | physical-adaptive | 0.0003576 | -0.0001635 to 0.0008272 | -0.0000556 to 0.0008382 | -0.0006562 to 0.0061047 |
| night/extra_omit | stack_contact-adaptive | 0.0000500 | -0.0000688 to 0.0001866 | -0.0000693 to 0.0002049 | -0.0006997 to 0.0008264 |
| night/extra_omit | equal-adaptive | 0.0000148 | -0.0000490 to 0.0001059 | -0.0000621 to 0.0001071 | -0.0001983 to 0.0002715 |
| night/extra_omit | constant-adaptive | 0.0000193 | -0.0000327 to 0.0000945 | -0.0000420 to 0.0000923 | -0.0000969 to 0.0002672 |
| night/extra_omit | rule-adaptive | 0.0000394 | -0.0000870 to 0.0001901 | -0.0001147 to 0.0002065 | -0.0005543 to 0.0005523 |
| night/outside_all | physical-adaptive | -0.0018068 | -0.0042796 to 0.0000466 | -0.0027698 to -0.0010155 | -0.0151443 to -0.0019697 |
| night/outside_all | stack_contact-adaptive | -0.0001472 | -0.0006144 to 0.0002341 | -0.0004253 to 0.0000970 | -0.0033180 to 0.0013075 |
| night/outside_all | equal-adaptive | -0.0002756 | -0.0005925 to -0.0000138 | -0.0004279 to -0.0001343 | -0.0024365 to -0.0002086 |
| night/outside_all | constant-adaptive | -0.0002322 | -0.0005050 to 0.0000014 | -0.0003673 to -0.0001104 | -0.0018641 to -0.0000495 |
| night/outside_all | rule-adaptive | -0.0002655 | -0.0006912 to 0.0000563 | -0.0004695 to -0.0000603 | -0.0031555 to -0.0004233 |
| night/outside_omit | physical-adaptive | -0.0002475 | -0.0009482 to 0.0004481 | -0.0008805 to 0.0003908 | -0.0057804 to 0.0000751 |
| night/outside_omit | stack_contact-adaptive | -0.0000063 | -0.0003036 to 0.0002807 | -0.0002146 to 0.0001819 | -0.0026930 to 0.0014690 |
| night/outside_omit | equal-adaptive | -0.0000940 | -0.0002513 to 0.0000434 | -0.0002049 to 0.0000132 | -0.0012960 to 0.0000175 |
| night/outside_omit | constant-adaptive | -0.0000704 | -0.0002086 to 0.0000505 | -0.0001688 to 0.0000221 | -0.0010042 to 0.0001409 |
| night/outside_omit | rule-adaptive | -0.0001321 | -0.0004209 to 0.0000872 | -0.0003091 to 0.0000403 | -0.0015879 to -0.0002363 |
| night/regional_all | physical-adaptive | 0.0006958 | 0.0002956 to 0.0011429 | 0.0001806 to 0.0014966 | 0.0006118 to 0.0028017 |
| night/regional_all | stack_contact-adaptive | 0.0000317 | -0.0000956 to 0.0001523 | -0.0000734 to 0.0001336 | -0.0000839 to 0.0003402 |
| night/regional_all | equal-adaptive | -0.0000189 | -0.0000683 to 0.0000314 | -0.0000688 to 0.0000202 | -0.0000908 to 0.0000924 |
| night/regional_all | constant-adaptive | -0.0000168 | -0.0000589 to 0.0000257 | -0.0000569 to 0.0000161 | -0.0000716 to 0.0000747 |
| night/regional_all | rule-adaptive | 0.0000027 | -0.0000908 to 0.0000980 | -0.0001213 to 0.0000931 | -0.0001737 to 0.0002430 |