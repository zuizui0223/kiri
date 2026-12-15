# Station fog | Vertical cloud–terrain proximity

[Design](FOG_CONTACT_DESIGN.md) · [Code](../scripts/fog_contact.py) · [Evaluation run and predictions](https://github.com/zuizui0223/kiri/actions/runs/49458857820) · [Unrounded results](evidence/fog_contact.json)

## Decision

Retain the physical reference for frequency estimation pending independent evaluation. The explicit proximity maps improved the joint residual CNN on the previously inspected outside-region night panel. Their gain was 4.27% relative to joint and 2.69% relative to a spatially constant central value. Both comparisons had positive block and date intervals. Below 1,500 m the gain over joint persisted but the block interval against center crossed zero. The 304 excluded night records contained zero fog reports, so they inform false-positive behavior only.

Against the physical reference, contact had higher outside-night AUC (0.831 vs 0.723) and AP (0.0537 vs 0.0422) but worse Brier and station-frequency RMSE. A reduction in fog-case error did not compensate for increased nonfog error. Spatial uncertainty for the Brier difference includes zero. Contact also did not beat archived north on outside-night Brier. Regional night Brier improved over physics by 3.84%, but joint already achieved a slightly lower loss there. No consistent daytime gain over joint.

All 40,239 held-out rows matched archived keys and labels. Recomputed physical probabilities matched archived scores within tolerance. Contact maps use a single ERA5 column across each relative relief patch, without an observed subgrid cloud surface. The outside region and year change together. The intervals omit refitting uncertainty and multiplicity adjustments. This exploratory comparison does not establish a causal mechanism or global MCI performance.

## Brier gain for contact

Comparator loss minus contact loss. Positive favors contact. Unadjusted 95% percentile intervals use separate two-degree block and UTC day resampling, conditional on fitted models.

| Panel | Comparator | Gain | Block interval | Day interval |
|---|---|---:|---|---|
| night/outside/all | weather | 0.0082174 | 0.0002960 to 0.0211966 | 0.0064615 to 0.0099615 |
| night/outside/all | joint | 0.0004784 | 0.0001102 to 0.0009236 | 0.0003051 to 0.0006690 |
| night/outside/all | center | 0.0002965 | 0.0000171 to 0.0007124 | 0.0001555 to 0.0004519 |
| night/outside/all | direct | 0.0020879 | -0.0000127 to 0.0066169 | 0.0014319 to 0.0027746 |
| night/outside/all | physical | -0.0005773 | -0.0018466 to 0.0004024 | -0.0010582 to -0.0001335 |
| night/outside/all | north | -0.0001250 | -0.0009029 to 0.0005273 | -0.0004834 to 0.0002255 |
| night/outside/lt1500 | weather | 0.0033805 | 0.0001191 to 0.0086478 | 0.0023298 to 0.0045504 |
| night/outside/lt1500 | joint | 0.0004120 | 0.0000707 to 0.0008567 | 0.0002404 to 0.0006078 |
| night/outside/lt1500 | center | 0.0001523 | -0.0000126 to 0.0003980 | 0.0000059 to 0.0003071 |
| night/outside/lt1500 | direct | 0.0001056 | -0.0000286 to 0.0002734 | -0.0000201 to 0.0002437 |
| night/outside/lt1500 | physical | -0.0002306 | -0.0012834 to 0.0006288 | -0.0007240 to 0.0002008 |
| night/outside/lt1500 | north | -0.0002780 | -0.0010237 to 0.0003073 | -0.0006675 to 0.0000845 |
| night/regional/all | weather | 0.0002015 | 0.0000128 to 0.0004165 | 0.0000213 to 0.0004827 |
| night/regional/all | joint | -0.0000359 | -0.0000753 to 0.0000002 | -0.0000976 to 0.0000050 |
| night/regional/all | center | 0.0000106 | -0.0000274 to 0.0000601 | -0.0000106 to 0.0000334 |
| night/regional/all | direct | 0.0000017 | -0.0000465 to 0.0000556 | -0.0000605 to 0.0000761 |
| night/regional/all | physical | 0.0003511 | 0.0001742 to 0.0005501 | 0.0001104 to 0.0006369 |
| night/regional/all | north | 0.0001938 | 0.0000243 to 0.0003925 | 0.0000312 to 0.0004244 |
| night/regional/lt1500 | weather | 0.0002090 | 0.0000160 to 0.0004203 | 0.0000242 to 0.0004940 |
| night/regional/lt1500 | joint | -0.0000344 | -0.0000723 to 0.0000058 | -0.0000972 to 0.0000078 |
| night/regional/lt1500 | center | 0.0000122 | -0.0000280 to 0.0000609 | -0.0000097 to 0.0000355 |
| night/regional/lt1500 | direct | 0.0000010 | -0.0000508 to 0.0000530 | -0.0000625 to 0.0000763 |
| night/regional/lt1500 | physical | 0.0003640 | 0.0001900 to 0.0005376 | 0.0001186 to 0.0006525 |
| night/regional/lt1500 | north | 0.0001944 | 0.0000210 to 0.0003904 | 0.0000310 to 0.0004260 |
| day/outside/all | weather | 0.0002980 | -0.0000103 to 0.0008005 | 0.0001015 to 0.0005128 |
| day/outside/all | joint | 0.0000158 | -0.0000345 to 0.0000795 | -0.0000616 to 0.0000934 |
| day/outside/all | center | -0.0002618 | -0.0009130 to 0.0000736 | -0.0003429 to -0.0001763 |
| day/outside/all | direct | -0.0002258 | -0.0007759 to 0.0000593 | -0.0003088 to -0.0001426 |
| day/outside/all | physical | -0.0010016 | -0.0037351 to 0.0004021 | -0.0012933 to -0.0006889 |
| day/outside/all | north | -0.0000663 | -0.0005256 to 0.0002284 | -0.0001963 to 0.0000573 |
| day/outside/lt1500 | weather | 0.0001026 | -0.0000395 to 0.0002914 | -0.0000362 to 0.0002491 |
| day/outside/lt1500 | joint | -0.0000039 | -0.0000450 to 0.0000421 | -0.0000606 to 0.0000569 |
| day/outside/lt1500 | center | 0.0000284 | -0.0000314 to 0.0001007 | -0.0000391 to 0.0001056 |
| day/outside/lt1500 | direct | 0.0000171 | -0.0000343 to 0.0000723 | -0.0000374 to 0.0000781 |
| day/outside/lt1500 | physical | 0.0002378 | 0.0000179 to 0.0004957 | 0.0000388 to 0.0004484 |
| day/outside/lt1500 | north | 0.0001118 | -0.0000051 to 0.0002689 | -0.0000113 to 0.0002380 |
| day/regional/all | weather | 0.0000089 | -0.0000443 to 0.0000627 | -0.0000413 to 0.0000552 |
| day/regional/all | joint | -0.0000145 | -0.0000363 to 0.0000050 | -0.0000336 to 0.0000037 |
| day/regional/all | center | -0.0000097 | -0.0000267 to 0.0000051 | -0.0000263 to 0.0000032 |
| day/regional/all | direct | -0.0000326 | -0.0000609 to -0.0000072 | -0.0000615 to -0.0000038 |
| day/regional/all | physical | 0.0000777 | -0.0000304 to 0.0001881 | -0.0000348 to 0.0001775 |
| day/regional/all | north | -0.0000313 | -0.0000818 to 0.0000163 | -0.0001003 to 0.0000214 |
| day/regional/lt1500 | weather | 0.0000088 | -0.0000422 to 0.0000661 | -0.0000419 to 0.0000553 |
| day/regional/lt1500 | joint | -0.0000147 | -0.0000372 to 0.0000055 | -0.0000339 to 0.0000037 |
| day/regional/lt1500 | center | -0.0000099 | -0.0000258 to 0.0000044 | -0.0000266 to 0.0000032 |
| day/regional/lt1500 | direct | -0.0000329 | -0.0000604 to -0.0000036 | -0.0000619 to -0.0000038 |
| day/regional/lt1500 | physical | 0.0000784 | -0.0000310 to 0.0001907 | -0.0000347 to 0.0001791 |
| day/regional/lt1500 | north | -0.0000314 | -0.0000810 to 0.0000187 | -0.0001010 to 0.0000218 |

## Scores

RMSE uses equally weighted station means. AP is average precision. Last two columns are mean squared errors by observed class. North is the archived multiscale CNN. Physical is the calibrated nearest-liquid-level proxy.

| Panel | Model | Fog / rows | Brier | RMSE | AUC | AP | Fog | Nonfog |
|---|---|---|---:|---:|---:|---:|---:|---:|
| night/outside/all | weather | 62/6024 | 0.0189398 | 0.0747678 | 0.8074850 | 0.0389628 | 0.8709488 | 0.0100796 |
| night/outside/all | joint | 62/6024 | 0.0112009 | 0.0355090 | 0.8256349 | 0.0486952 | 0.8904976 | 0.0020569 |
| night/outside/all | center | 62/6024 | 0.0110190 | 0.0349644 | 0.8291275 | 0.0498110 | 0.8954388 | 0.0018218 |
| night/outside/all | contact | 62/6024 | 0.0107225 | 0.0338605 | 0.8309346 | 0.0536888 | 0.8850527 | 0.0016301 |
| night/outside/all | direct | 62/6024 | 0.0128104 | 0.0481554 | 0.8183874 | 0.0467271 | 0.8874839 | 0.0037145 |
| night/outside/all | physical | 62/6024 | 0.0101451 | 0.0291347 | 0.7231593 | 0.0421741 | 0.9119197 | 0.0007674 |
| night/outside/all | north | 62/6024 | 0.0105975 | 0.0341447 | 0.8121355 | 0.0454489 | 0.9193822 | 0.0011468 |
| night/outside/lt1500 | weather | 62/5720 | 0.0142833 | 0.0443210 | 0.8126005 | 0.0494890 | 0.8709488 | 0.0048960 |
| night/outside/lt1500 | joint | 62/5720 | 0.0113148 | 0.0325251 | 0.8297586 | 0.0601743 | 0.8904976 | 0.0016808 |
| night/outside/lt1500 | center | 62/5720 | 0.0110551 | 0.0313693 | 0.8328231 | 0.0638129 | 0.8954388 | 0.0013641 |
| night/outside/lt1500 | contact | 62/5720 | 0.0109028 | 0.0316168 | 0.8348499 | 0.0665728 | 0.8850527 | 0.0013239 |
| night/outside/lt1500 | direct | 62/5720 | 0.0110084 | 0.0317516 | 0.8229056 | 0.0662606 | 0.8874839 | 0.0014040 |
| night/outside/lt1500 | physical | 62/5720 | 0.0106722 | 0.0296818 | 0.7227776 | 0.0426934 | 0.9119197 | 0.0007964 |
| night/outside/lt1500 | north | 62/5720 | 0.0106248 | 0.0311759 | 0.8148326 | 0.0568869 | 0.9193822 | 0.0006667 |
| night/regional/all | weather | 144/14823 | 0.0089847 | 0.0126974 | 0.9071959 | 0.1423597 | 0.8837669 | 0.0004032 |
| night/regional/all | joint | 144/14823 | 0.0087473 | 0.0122308 | 0.9204887 | 0.1750155 | 0.8522129 | 0.0004729 |
| night/regional/all | center | 144/14823 | 0.0087938 | 0.0122657 | 0.9185283 | 0.1666615 | 0.8586513 | 0.0004568 |
| night/regional/all | contact | 144/14823 | 0.0087832 | 0.0122298 | 0.9205327 | 0.1755170 | 0.8564828 | 0.0004673 |
| night/regional/all | direct | 144/14823 | 0.0087849 | 0.0122021 | 0.9223958 | 0.1672885 | 0.8571466 | 0.0004626 |
| night/regional/all | physical | 144/14823 | 0.0091343 | 0.0139535 | 0.7693488 | 0.1054384 | 0.8768592 | 0.0006220 |
| night/regional/all | north | 144/14823 | 0.0089770 | 0.0122960 | 0.9039354 | 0.1319377 | 0.8784661 | 0.0004474 |
| night/regional/lt1500 | weather | 141/14701 | 0.0088702 | 0.0125647 | 0.9097459 | 0.1425640 | 0.8829285 | 0.0004057 |
| night/regional/lt1500 | joint | 141/14701 | 0.0086268 | 0.0120633 | 0.9240073 | 0.1765322 | 0.8502595 | 0.0004764 |
| night/regional/lt1500 | center | 141/14701 | 0.0086734 | 0.0120957 | 0.9222079 | 0.1680924 | 0.8567871 | 0.0004602 |
| night/regional/lt1500 | contact | 141/14701 | 0.0086612 | 0.0120555 | 0.9244374 | 0.1774610 | 0.8544201 | 0.0004708 |
| night/regional/lt1500 | direct | 141/14701 | 0.0086622 | 0.0120188 | 0.9263069 | 0.1691980 | 0.8550057 | 0.0004662 |
| night/regional/lt1500 | physical | 141/14701 | 0.0090252 | 0.0139177 | 0.7687963 | 0.1049619 | 0.8764839 | 0.0006247 |
| night/regional/lt1500 | north | 141/14701 | 0.0088556 | 0.0121164 | 0.9079154 | 0.1333212 | 0.8767486 | 0.0004509 |
| day/outside/all | weather | 53/6407 | 0.0092886 | 0.0377401 | 0.8840160 | 0.0501016 | 0.9247702 | 0.0016524 |
| day/outside/all | joint | 53/6407 | 0.0090064 | 0.0358396 | 0.8843070 | 0.0568325 | 0.9099147 | 0.0014917 |
| day/outside/all | center | 53/6407 | 0.0087288 | 0.0329751 | 0.8771595 | 0.0541266 | 0.9168569 | 0.0011539 |
| day/outside/all | contact | 53/6407 | 0.0089906 | 0.0367414 | 0.8823145 | 0.0537150 | 0.9053262 | 0.0015141 |
| day/outside/all | direct | 53/6407 | 0.0087648 | 0.0329972 | 0.8902430 | 0.0570790 | 0.9129824 | 0.0012225 |
| day/outside/all | physical | 53/6407 | 0.0079890 | 0.0203995 | 0.7631977 | 0.0580347 | 0.9397743 | 0.0002168 |
| day/outside/all | north | 53/6407 | 0.0089243 | 0.0342681 | 0.8806219 | 0.0489211 | 0.9267350 | 0.0012686 |
| day/outside/lt1500 | weather | 53/6105 | 0.0082473 | 0.0209300 | 0.8902686 | 0.1102954 | 0.9247702 | 0.0002209 |
| day/outside/lt1500 | joint | 53/6105 | 0.0081408 | 0.0200980 | 0.8912070 | 0.1292479 | 0.9099147 | 0.0002435 |
| day/outside/lt1500 | center | 53/6105 | 0.0081731 | 0.0202108 | 0.8835532 | 0.1260893 | 0.9168569 | 0.0002153 |
| day/outside/lt1500 | contact | 53/6105 | 0.0081447 | 0.0197934 | 0.8892866 | 0.1217311 | 0.9053262 | 0.0002877 |
| day/outside/lt1500 | direct | 53/6105 | 0.0081618 | 0.0204479 | 0.8984618 | 0.1241470 | 0.9129824 | 0.0002379 |
| day/outside/lt1500 | physical | 53/6105 | 0.0083825 | 0.0209027 | 0.7617660 | 0.0583137 | 0.9397743 | 0.0002259 |
| day/outside/lt1500 | north | 53/6105 | 0.0082565 | 0.0216930 | 0.8892928 | 0.0980736 | 0.9267350 | 0.0002129 |
| day/regional/all | weather | 63/12985 | 0.0047214 | 0.0104690 | 0.9100427 | 0.0527936 | 0.9268817 | 0.0002255 |
| day/regional/all | joint | 63/12985 | 0.0046979 | 0.0100398 | 0.9190995 | 0.0519804 | 0.9298501 | 0.0001875 |
| day/regional/all | center | 63/12985 | 0.0047027 | 0.0102626 | 0.9127623 | 0.0498780 | 0.9318985 | 0.0001823 |
| day/regional/all | contact | 63/12985 | 0.0047125 | 0.0102854 | 0.9137057 | 0.0459464 | 0.9350985 | 0.0001765 |
| day/regional/all | direct | 63/12985 | 0.0046799 | 0.0100452 | 0.9254207 | 0.0576032 | 0.9253950 | 0.0001910 |
| day/regional/all | physical | 63/12985 | 0.0047902 | 0.0112808 | 0.7599400 | 0.0320139 | 0.9366351 | 0.0002471 |
| day/regional/all | north | 63/12985 | 0.0046812 | 0.0101559 | 0.9267178 | 0.0611282 | 0.9152866 | 0.0002416 |
| day/regional/lt1500 | weather | 63/12888 | 0.0047565 | 0.0105488 | 0.9096049 | 0.0528445 | 0.9268817 | 0.0002267 |
| day/regional/lt1500 | joint | 63/12888 | 0.0047329 | 0.0101168 | 0.9186906 | 0.0520595 | 0.9298501 | 0.0001885 |
| day/regional/lt1500 | center | 63/12888 | 0.0047378 | 0.0103408 | 0.9123166 | 0.0499457 | 0.9318985 | 0.0001833 |
| day/regional/lt1500 | contact | 63/12888 | 0.0047477 | 0.0103645 | 0.9132560 | 0.0460094 | 0.9350985 | 0.0001775 |
| day/regional/lt1500 | direct | 63/12888 | 0.0047148 | 0.0101228 | 0.9250200 | 0.0576510 | 0.9253950 | 0.0001922 |
| day/regional/lt1500 | physical | 63/12888 | 0.0048261 | 0.0113554 | 0.7596250 | 0.0320284 | 0.9366351 | 0.0002488 |
| day/regional/lt1500 | north | 63/12888 | 0.0047163 | 0.0102352 | 0.9262712 | 0.0611427 | 0.9152866 | 0.0002433 |
