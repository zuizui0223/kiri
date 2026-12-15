# Kiri | Stacking and station-frequency results

[Design](FOG_STACK_DESIGN.md) · [Training and raw predictions](https://github.com/zuizui0223/kiri/actions/runs/49459954942) · [Paired replay](https://github.com/zuizui0223/kiri/actions/runs/49460533093) · [Full results](evidence/fog_stack.json)

Keep the physical reference for geographic transfer. In 6,024 outside-night records the stack improved observed AUC from 0.831 for contact to 0.846, but its Brier loss exceeded physical by 0.001660 and its station RMSE exceeded physical by 0.709 percentage points. The spatial Brier interval spans zero. Both date Brier and spatial station RMSE intervals favor physical. Mean predicted rates were 1.56% stacked and 1.71% physical against 1.03% observed. Matching the aggregate rate alone would miss the larger station errors. Regional night performance improved against physical on both losses. Year and geography change together.

Frequency training increased night Brier against grouped controls on both panels. This comparison pertains to penalty 10 on training station means. At night 100 m had the lowest outside Brier of the four widths. These are sensitivity checks on previously examined data, with no universal optimum inferred.

## Replay status

Training wrote predictions before checking archived scores. Night contact reproduced exactly. Day failed the strict archived prediction check (maximum absolute drift 0.019097, cause unresolved). The separate replay paired all 40,239 rows on station, slot, day, panel, block and label, verified physical predictions, and retained both archived and current baselines. Day contrasts are provisional. The replay validates calculations on saved predictions, not exact reproducibility of day training.

Physical uses a calibrated nearest-liquid-level proxy. Contact is the 100 m proximity residual CNN. Grouped changes minibatches to keep stations intact. Frequency adds the station penalty to grouped. Stack combines physical prior and corresponding total network margin using logistic regression on held-out 2024 calibration dates. Coefficients in JSON follow intercept, physical, network. Width variants change the map scale only. No new independent validation or global product change.

## Scores

Station RMSE gives each station equal weight. AP denotes average precision. Class errors are mean squared probability errors.

| Set | Model | Events / n | Brier | Station RMSE | AUC | AP | Fog error | Nonfog error |
|---|---|---|---:|---:|---:|---:|---:|---:|
| night/outside/all | physical | 62/6024 | 0.0101451 | 0.0291347 | 0.7231593 | 0.0421741 | 0.9119197 | 0.0007674 |
| night/outside/all | contact | 62/6024 | 0.0107225 | 0.0338605 | 0.8309346 | 0.0536888 | 0.8850527 | 0.0016301 |
| night/outside/all | stack_contact | 62/6024 | 0.0118047 | 0.0362245 | 0.8463711 | 0.0610072 | 0.8405163 | 0.0031868 |
| night/outside/all | grouped | 62/6024 | 0.0129487 | 0.0462021 | 0.8085563 | 0.0433155 | 0.8771901 | 0.0039613 |
| night/outside/all | stack_grouped | 62/6024 | 0.0147389 | 0.0489771 | 0.8260164 | 0.0504747 | 0.8408578 | 0.0061479 |
| night/outside/all | frequency | 62/6024 | 0.0176865 | 0.0797379 | 0.7977527 | 0.0326479 | 0.8746317 | 0.0087750 |
| night/outside/all | stack_frequency | 62/6024 | 0.0184582 | 0.0734616 | 0.8208831 | 0.0586605 | 0.8362955 | 0.0099534 |
| night/outside/all | w50 | 62/6024 | 0.0109971 | 0.0347798 | 0.8273880 | 0.0514579 | 0.8812962 | 0.0019467 |
| night/outside/all | w200 | 62/6024 | 0.0109589 | 0.0342128 | 0.8230189 | 0.0515091 | 0.8877516 | 0.0018410 |
| night/outside/all | w400 | 62/6024 | 0.0110676 | 0.0359188 | 0.8232299 | 0.0481809 | 0.8889201 | 0.0019386 |
| night/outside/all | archived | 62/6024 | 0.0107225 | 0.0338605 | 0.8309346 | 0.0536888 | 0.8850527 | 0.0016301 |
| night/outside/lt1500 | physical | 62/5720 | 0.0106722 | 0.0296818 | 0.7227776 | 0.0426934 | 0.9119197 | 0.0007964 |
| night/outside/lt1500 | contact | 62/5720 | 0.0109028 | 0.0316168 | 0.8348499 | 0.0665728 | 0.8850527 | 0.0013239 |
| night/outside/lt1500 | stack_contact | 62/5720 | 0.0122513 | 0.0360030 | 0.8491830 | 0.0659965 | 0.8405163 | 0.0031753 |
| night/outside/lt1500 | grouped | 62/5720 | 0.0126677 | 0.0398400 | 0.8139004 | 0.0511776 | 0.8771901 | 0.0031944 |
| night/outside/lt1500 | stack_grouped | 62/5720 | 0.0151220 | 0.0475784 | 0.8306822 | 0.0561165 | 0.8408578 | 0.0060736 |
| night/outside/lt1500 | frequency | 62/5720 | 0.0131706 | 0.0487616 | 0.8060140 | 0.0459238 | 0.8746317 | 0.0037307 |
| night/outside/lt1500 | stack_frequency | 62/5720 | 0.0164011 | 0.0580940 | 0.8285457 | 0.0658010 | 0.8362955 | 0.0074167 |
| night/outside/lt1500 | w50 | 62/5720 | 0.0112370 | 0.0328705 | 0.8313037 | 0.0615149 | 0.8812962 | 0.0017030 |
| night/outside/lt1500 | w200 | 62/5720 | 0.0111155 | 0.0318496 | 0.8265060 | 0.0633899 | 0.8877516 | 0.0015094 |
| night/outside/lt1500 | w400 | 62/5720 | 0.0111226 | 0.0323636 | 0.8274496 | 0.0610339 | 0.8889201 | 0.0015038 |
| night/outside/lt1500 | archived | 62/5720 | 0.0109028 | 0.0316168 | 0.8348499 | 0.0665728 | 0.8850527 | 0.0013239 |
| night/regional/all | physical | 144/14823 | 0.0091343 | 0.0139535 | 0.7693488 | 0.1054384 | 0.8768592 | 0.0006220 |
| night/regional/all | contact | 144/14823 | 0.0087832 | 0.0122298 | 0.9205327 | 0.1755170 | 0.8564828 | 0.0004673 |
| night/regional/all | stack_contact | 144/14823 | 0.0084702 | 0.0125209 | 0.9291349 | 0.2122877 | 0.7717385 | 0.0009826 |
| night/regional/all | grouped | 144/14823 | 0.0086462 | 0.0122017 | 0.9226167 | 0.2031193 | 0.8422150 | 0.0004689 |
| night/regional/all | stack_grouped | 144/14823 | 0.0083816 | 0.0125363 | 0.9292484 | 0.2283588 | 0.7623869 | 0.0009849 |
| night/regional/all | frequency | 144/14823 | 0.0088827 | 0.0124606 | 0.9180036 | 0.1753275 | 0.8769344 | 0.0003672 |
| night/regional/all | stack_frequency | 144/14823 | 0.0085053 | 0.0127552 | 0.9253313 | 0.2056124 | 0.7927581 | 0.0008118 |
| night/regional/all | w50 | 144/14823 | 0.0087915 | 0.0122458 | 0.9199026 | 0.1643756 | 0.8561322 | 0.0004792 |
| night/regional/all | w200 | 144/14823 | 0.0087770 | 0.0122051 | 0.9209926 | 0.1759378 | 0.8570769 | 0.0004552 |
| night/regional/all | w400 | 144/14823 | 0.0087926 | 0.0122723 | 0.9192436 | 0.1720255 | 0.8575999 | 0.0004658 |
| night/regional/all | archived | 144/14823 | 0.0087832 | 0.0122298 | 0.9205327 | 0.1755170 | 0.8564828 | 0.0004673 |
| night/regional/lt1500 | physical | 141/14701 | 0.0090252 | 0.0139177 | 0.7687963 | 0.1049619 | 0.8764839 | 0.0006247 |
| night/regional/lt1500 | contact | 141/14701 | 0.0086612 | 0.0120555 | 0.9244374 | 0.1774610 | 0.8544201 | 0.0004708 |
| night/regional/lt1500 | stack_contact | 141/14701 | 0.0083530 | 0.0123810 | 0.9323923 | 0.2135618 | 0.7686887 | 0.0009898 |
| night/regional/lt1500 | grouped | 141/14701 | 0.0085264 | 0.0120343 | 0.9254871 | 0.2048319 | 0.8401958 | 0.0004724 |
| night/regional/lt1500 | stack_grouped | 141/14701 | 0.0082680 | 0.0124042 | 0.9317741 | 0.2292514 | 0.7595945 | 0.0009921 |
| night/regional/lt1500 | frequency | 141/14701 | 0.0087637 | 0.0123058 | 0.9205372 | 0.1766479 | 0.8755373 | 0.0003698 |
| night/regional/lt1500 | stack_frequency | 141/14701 | 0.0083925 | 0.0126376 | 0.9275237 | 0.2061049 | 0.7906225 | 0.0008173 |
| night/regional/lt1500 | w50 | 141/14701 | 0.0086710 | 0.0120764 | 0.9233443 | 0.1658542 | 0.8542108 | 0.0004827 |
| night/regional/lt1500 | w200 | 141/14701 | 0.0086560 | 0.0120325 | 0.9245246 | 0.1776418 | 0.8551359 | 0.0004586 |
| night/regional/lt1500 | w400 | 141/14701 | 0.0086731 | 0.0121084 | 0.9226132 | 0.1734100 | 0.8558364 | 0.0004691 |
| night/regional/lt1500 | archived | 141/14701 | 0.0086612 | 0.0120555 | 0.9244374 | 0.1774610 | 0.8544201 | 0.0004708 |
| day/outside/all | physical | 53/6407 | 0.0079890 | 0.0203995 | 0.7631977 | 0.0580347 | 0.9397743 | 0.0002168 |
| day/outside/all | contact | 53/6407 | 0.0089100 | 0.0357746 | 0.8819433 | 0.0537095 | 0.9053449 | 0.0014327 |
| day/outside/all | stack_contact | 53/6407 | 0.0081709 | 0.0274383 | 0.8899935 | 0.0863015 | 0.8732621 | 0.0009550 |
| day/outside/all | grouped | 53/6407 | 0.0084692 | 0.0307484 | 0.8925057 | 0.0593982 | 0.9037927 | 0.0010012 |
| day/outside/all | stack_grouped | 53/6407 | 0.0079703 | 0.0243963 | 0.8976042 | 0.0940955 | 0.8869547 | 0.0006385 |
| day/outside/all | frequency | 53/6407 | 0.0102633 | 0.0506979 | 0.8966362 | 0.0560038 | 0.9124969 | 0.0027376 |
| day/outside/all | stack_frequency | 53/6407 | 0.0091858 | 0.0406097 | 0.8990741 | 0.0588508 | 0.8960334 | 0.0017884 |
| day/outside/all | w50 | 53/6407 | 0.0089323 | 0.0352347 | 0.8814177 | 0.0541258 | 0.9137405 | 0.0013852 |
| day/outside/all | w200 | 53/6407 | 0.0090114 | 0.0362407 | 0.8830955 | 0.0565359 | 0.9116059 | 0.0014827 |
| day/outside/all | w400 | 53/6407 | 0.0084531 | 0.0295798 | 0.8820621 | 0.0540885 | 0.9107454 | 0.0009269 |
| day/outside/all | archived | 53/6407 | 0.0089906 | 0.0367414 | 0.8823145 | 0.0537150 | 0.9053262 | 0.0015141 |
| day/outside/lt1500 | physical | 53/6105 | 0.0083825 | 0.0209027 | 0.7617660 | 0.0583137 | 0.9397743 | 0.0002259 |
| day/outside/lt1500 | contact | 53/6105 | 0.0081474 | 0.0197786 | 0.8888782 | 0.1205291 | 0.9053449 | 0.0002903 |
| day/outside/lt1500 | stack_contact | 53/6105 | 0.0079979 | 0.0185768 | 0.8963761 | 0.1449636 | 0.8732621 | 0.0004204 |
| day/outside/lt1500 | grouped | 53/6105 | 0.0080957 | 0.0201107 | 0.9008748 | 0.1423718 | 0.9037927 | 0.0002517 |
| day/outside/lt1500 | stack_grouped | 53/6105 | 0.0080164 | 0.0192182 | 0.9050774 | 0.1466836 | 0.8869547 | 0.0003191 |
| day/outside/lt1500 | frequency | 53/6105 | 0.0081224 | 0.0206008 | 0.9063338 | 0.1563593 | 0.9124969 | 0.0002024 |
| day/outside/lt1500 | stack_frequency | 53/6105 | 0.0080602 | 0.0196510 | 0.9084974 | 0.1508425 | 0.8960334 | 0.0002838 |
| day/outside/lt1500 | w50 | 53/6105 | 0.0081731 | 0.0202986 | 0.8880052 | 0.1202718 | 0.9137405 | 0.0002426 |
| day/outside/lt1500 | w200 | 53/6105 | 0.0081591 | 0.0201362 | 0.8895640 | 0.1216160 | 0.9116059 | 0.0002472 |
| day/outside/lt1500 | w400 | 53/6105 | 0.0081870 | 0.0203852 | 0.8883637 | 0.1109275 | 0.9107454 | 0.0002829 |
| day/outside/lt1500 | archived | 53/6105 | 0.0081447 | 0.0197934 | 0.8892866 | 0.1217311 | 0.9053262 | 0.0002877 |
| day/regional/all | physical | 63/12985 | 0.0047902 | 0.0112808 | 0.7599400 | 0.0320139 | 0.9366351 | 0.0002471 |
| day/regional/all | contact | 63/12985 | 0.0047111 | 0.0103015 | 0.9137069 | 0.0466105 | 0.9343390 | 0.0001787 |
| day/regional/all | stack_contact | 63/12985 | 0.0047257 | 0.0103834 | 0.9304631 | 0.0534413 | 0.9249319 | 0.0002393 |
| day/regional/all | grouped | 63/12985 | 0.0046936 | 0.0102638 | 0.9253457 | 0.0541921 | 0.9268553 | 0.0001977 |
| day/regional/all | stack_grouped | 63/12985 | 0.0046975 | 0.0103221 | 0.9352243 | 0.0565746 | 0.9205533 | 0.0002323 |
| day/regional/all | frequency | 63/12985 | 0.0046643 | 0.0102726 | 0.9315269 | 0.0618456 | 0.9263659 | 0.0001707 |
| day/regional/all | stack_frequency | 63/12985 | 0.0046750 | 0.0103394 | 0.9376589 | 0.0631427 | 0.9202254 | 0.0002113 |
| day/regional/all | w50 | 63/12985 | 0.0046969 | 0.0100574 | 0.9148247 | 0.0534624 | 0.9300206 | 0.0001856 |
| day/regional/all | w200 | 63/12985 | 0.0046899 | 0.0100753 | 0.9172729 | 0.0562237 | 0.9287403 | 0.0001848 |
| day/regional/all | w400 | 63/12985 | 0.0046952 | 0.0101654 | 0.9207283 | 0.0541688 | 0.9287435 | 0.0001901 |
| day/regional/all | archived | 63/12985 | 0.0047125 | 0.0102854 | 0.9137057 | 0.0459464 | 0.9350985 | 0.0001765 |
| day/regional/lt1500 | physical | 63/12888 | 0.0048261 | 0.0113554 | 0.7596250 | 0.0320284 | 0.9366351 | 0.0002488 |
| day/regional/lt1500 | contact | 63/12888 | 0.0047462 | 0.0103807 | 0.9132535 | 0.0466703 | 0.9343390 | 0.0001798 |
| day/regional/lt1500 | stack_contact | 63/12888 | 0.0047612 | 0.0104646 | 0.9300560 | 0.0534679 | 0.9249319 | 0.0002410 |
| day/regional/lt1500 | grouped | 63/12888 | 0.0047287 | 0.0103435 | 0.9249296 | 0.0542366 | 0.9268553 | 0.0001989 |
| day/regional/lt1500 | stack_grouped | 63/12888 | 0.0047327 | 0.0104028 | 0.9348346 | 0.0565980 | 0.9205533 | 0.0002340 |
| day/regional/lt1500 | frequency | 63/12888 | 0.0046994 | 0.0103534 | 0.9310882 | 0.0618545 | 0.9263659 | 0.0001719 |
| day/regional/lt1500 | stack_frequency | 63/12888 | 0.0047102 | 0.0104209 | 0.9372456 | 0.0631476 | 0.9202254 | 0.0002129 |
| day/regional/lt1500 | w50 | 63/12888 | 0.0047319 | 0.0101347 | 0.9143798 | 0.0535233 | 0.9300206 | 0.0001867 |
| day/regional/lt1500 | w200 | 63/12888 | 0.0047248 | 0.0101521 | 0.9168539 | 0.0563146 | 0.9287403 | 0.0001858 |
| day/regional/lt1500 | w400 | 63/12888 | 0.0047302 | 0.0102431 | 0.9203206 | 0.0542409 | 0.9287435 | 0.0001912 |
| day/regional/lt1500 | archived | 63/12888 | 0.0047477 | 0.0103645 | 0.9132560 | 0.0460094 | 0.9350985 | 0.0001775 |

## Paired differences

First model minus second. Positive values favor the second model. Separate percentile 95% intervals based on 2,000 draws per grouping, conditional on the fits. Block resampling of station errors repeats each complete station according to the multiplicity of its two-degree block.

| Set | Difference | Brier gain | Spatial Brier | Date Brier | Spatial station RMSE |
|---|---|---:|---|---|---|
| night/outside/all | archived-contact | 0.0000000 | 0.0000000 to 0.0000000 | 0.0000000 to 0.0000000 | 0.0000000 to 0.0000000 |
| night/outside/all | archived-stack_contact | -0.0010823 | -0.0024800 to 0.0002362 | -0.0016693 to -0.0005068 | -0.0083105 to 0.0035010 |
| night/outside/all | physical-stack_contact | -0.0016596 | -0.0038955 to 0.0000368 | -0.0025419 to -0.0008796 | -0.0136826 to -0.0012471 |
| night/outside/all | contact-stack_contact | -0.0010823 | -0.0024800 to 0.0002362 | -0.0016693 to -0.0005068 | -0.0083105 to 0.0035010 |
| night/outside/all | physical-stack_frequency | -0.0083131 | -0.0169783 to -0.0014176 | -0.0098859 to -0.0068618 | -0.0764160 to -0.0112615 |
| night/outside/all | grouped-frequency | -0.0047378 | -0.0146165 to 0.0003861 | -0.0056879 to -0.0037647 | -0.0664758 to -0.0006441 |
| night/outside/all | stack_grouped-stack_frequency | -0.0037193 | -0.0100822 to 0.0001366 | -0.0044616 to -0.0029969 | -0.0497651 to -0.0009968 |
| night/outside/all | contact-frequency | -0.0069640 | -0.0185549 to -0.0006555 | -0.0081499 to -0.0057872 | -0.0871821 to -0.0054918 |
| night/outside/all | contact-w50 | -0.0002747 | -0.0007546 to 0.0000367 | -0.0004412 to -0.0001298 | -0.0029273 to 0.0002941 |
| night/outside/all | contact-w200 | -0.0002365 | -0.0005398 to -0.0000297 | -0.0003939 to -0.0000952 | -0.0012214 to 0.0008882 |
| night/outside/all | contact-w400 | -0.0003451 | -0.0007311 to -0.0000592 | -0.0004719 to -0.0002193 | -0.0047557 to -0.0001100 |
| night/outside/lt1500 | archived-contact | 0.0000000 | 0.0000000 to 0.0000000 | 0.0000000 to 0.0000000 | 0.0000000 to 0.0000000 |
| night/outside/lt1500 | archived-stack_contact | -0.0013485 | -0.0027890 to -0.0001221 | -0.0019431 to -0.0007799 | -0.0101848 to -0.0003162 |
| night/outside/lt1500 | physical-stack_contact | -0.0015792 | -0.0038693 to 0.0002164 | -0.0025419 to -0.0007645 | -0.0129346 to -0.0001188 |
| night/outside/lt1500 | contact-stack_contact | -0.0013485 | -0.0027890 to -0.0001221 | -0.0019431 to -0.0007799 | -0.0101848 to -0.0003162 |
| night/outside/lt1500 | physical-stack_frequency | -0.0057289 | -0.0124208 to -0.0001474 | -0.0072154 to -0.0043406 | -0.0514901 to -0.0013737 |
| night/outside/lt1500 | grouped-frequency | -0.0005028 | -0.0019016 to 0.0006063 | -0.0008841 to -0.0000973 | -0.0194225 to -0.0002777 |
| night/outside/lt1500 | stack_grouped-stack_frequency | -0.0012791 | -0.0035117 to 0.0003170 | -0.0017617 to -0.0007965 | -0.0212976 to -0.0003733 |
| night/outside/lt1500 | contact-frequency | -0.0022678 | -0.0047938 to -0.0001414 | -0.0028125 to -0.0017043 | -0.0326613 to -0.0005348 |
| night/outside/lt1500 | contact-w50 | -0.0003342 | -0.0008189 to -0.0000419 | -0.0004972 to -0.0001933 | -0.0034949 to -0.0001086 |
| night/outside/lt1500 | contact-w200 | -0.0002127 | -0.0005254 to -0.0000056 | -0.0003659 to -0.0000748 | -0.0011830 to 0.0010356 |
| night/outside/lt1500 | contact-w400 | -0.0002198 | -0.0004780 to -0.0000262 | -0.0003352 to -0.0001107 | -0.0017806 to -0.0000579 |
| night/regional/all | archived-contact | 0.0000000 | 0.0000000 to 0.0000000 | 0.0000000 to 0.0000000 | 0.0000000 to 0.0000000 |
| night/regional/all | archived-stack_contact | 0.0003130 | -0.0000375 to 0.0006873 | -0.0000831 to 0.0009007 | -0.0008382 to 0.0002548 |
| night/regional/all | physical-stack_contact | 0.0006641 | 0.0002799 to 0.0010854 | 0.0001721 to 0.0014003 | 0.0005242 to 0.0026270 |
| night/regional/all | contact-stack_contact | 0.0003130 | -0.0000375 to 0.0006873 | -0.0000831 to 0.0009007 | -0.0008382 to 0.0002548 |
| night/regional/all | physical-stack_frequency | 0.0006290 | 0.0002885 to 0.0010040 | 0.0001920 to 0.0013103 | 0.0002923 to 0.0023956 |
| night/regional/all | grouped-frequency | -0.0002365 | -0.0004038 to -0.0000984 | -0.0006518 to -0.0000106 | -0.0004151 to -0.0000966 |
| night/regional/all | stack_grouped-stack_frequency | -0.0001237 | -0.0002842 to 0.0000206 | -0.0003883 to 0.0000407 | -0.0004295 to 0.0000013 |
| night/regional/all | contact-frequency | -0.0000995 | -0.0001778 to -0.0000241 | -0.0002742 to 0.0000149 | -0.0004221 to -0.0000480 |
| night/regional/all | contact-w50 | -0.0000083 | -0.0000372 to 0.0000171 | -0.0000272 to 0.0000121 | -0.0000886 to 0.0000676 |
| night/regional/all | contact-w200 | 0.0000062 | -0.0000471 to 0.0000528 | -0.0000230 to 0.0000344 | -0.0000789 to 0.0001402 |
| night/regional/all | contact-w400 | -0.0000094 | -0.0000554 to 0.0000335 | -0.0000412 to 0.0000280 | -0.0001824 to 0.0000736 |
| night/regional/lt1500 | archived-contact | 0.0000000 | 0.0000000 to 0.0000000 | 0.0000000 to 0.0000000 | 0.0000000 to 0.0000000 |
| night/regional/lt1500 | archived-stack_contact | 0.0003082 | -0.0000375 to 0.0006682 | -0.0000901 to 0.0008999 | -0.0008891 to 0.0002169 |
| night/regional/lt1500 | physical-stack_contact | 0.0006722 | 0.0002716 to 0.0010650 | 0.0001764 to 0.0014106 | 0.0006620 to 0.0026596 |
| night/regional/lt1500 | contact-stack_contact | 0.0003082 | -0.0000375 to 0.0006682 | -0.0000901 to 0.0008999 | -0.0008891 to 0.0002169 |
| night/regional/lt1500 | physical-stack_frequency | 0.0006327 | 0.0002868 to 0.0009863 | 0.0001940 to 0.0013226 | 0.0003360 to 0.0024455 |
| night/regional/lt1500 | grouped-frequency | -0.0002373 | -0.0003949 to -0.0000931 | -0.0006567 to -0.0000100 | -0.0004234 to -0.0001127 |
| night/regional/lt1500 | stack_grouped-stack_frequency | -0.0001245 | -0.0002737 to 0.0000194 | -0.0003883 to 0.0000408 | -0.0004420 to -0.0000127 |
| night/regional/lt1500 | contact-frequency | -0.0001025 | -0.0001854 to -0.0000266 | -0.0002780 to 0.0000132 | -0.0004449 to -0.0000732 |
| night/regional/lt1500 | contact-w50 | -0.0000098 | -0.0000397 to 0.0000171 | -0.0000281 to 0.0000098 | -0.0000977 to 0.0000652 |
| night/regional/lt1500 | contact-w200 | 0.0000052 | -0.0000482 to 0.0000538 | -0.0000240 to 0.0000325 | -0.0000854 to 0.0001434 |
| night/regional/lt1500 | contact-w400 | -0.0000119 | -0.0000561 to 0.0000317 | -0.0000457 to 0.0000263 | -0.0001981 to 0.0000653 |
| day/outside/all | archived-contact | 0.0000806 | -0.0000096 to 0.0002657 | 0.0000622 to 0.0000973 | -0.0000830 to 0.0019173 |
| day/outside/all | archived-stack_contact | 0.0008197 | -0.0000038 to 0.0024036 | 0.0005647 to 0.0011129 | 0.0002131 to 0.0180303 |
| day/outside/all | physical-stack_contact | -0.0001818 | -0.0015302 to 0.0006750 | -0.0004778 to 0.0001596 | -0.0232122 to 0.0042390 |
| day/outside/all | contact-stack_contact | 0.0007391 | -0.0000031 to 0.0021316 | 0.0004958 to 0.0010343 | 0.0002645 to 0.0161052 |
| day/outside/all | physical-stack_frequency | -0.0011968 | -0.0046117 to 0.0005486 | -0.0014968 to -0.0008773 | -0.0492972 to 0.0020168 |
| day/outside/all | grouped-frequency | -0.0017941 | -0.0056433 to 0.0000102 | -0.0020393 to -0.0015310 | -0.0389218 to 0.0001755 |
| day/outside/all | stack_grouped-stack_frequency | -0.0012156 | -0.0037661 to -0.0000043 | -0.0013924 to -0.0010302 | -0.0337983 to 0.0001555 |
| day/outside/all | contact-frequency | -0.0013533 | -0.0043864 to 0.0001016 | -0.0015580 to -0.0011415 | -0.0282323 to 0.0003691 |
| day/outside/all | contact-w50 | -0.0000223 | -0.0000919 to 0.0000357 | -0.0001037 to 0.0000607 | -0.0011083 to 0.0015905 |
| day/outside/all | contact-w200 | -0.0001014 | -0.0003391 to 0.0000529 | -0.0001988 to -0.0000073 | -0.0012508 to 0.0003799 |
| day/outside/all | contact-w400 | 0.0004569 | -0.0000828 to 0.0015651 | 0.0003663 to 0.0005389 | -0.0011010 to 0.0135598 |
| day/outside/lt1500 | archived-contact | -0.0000027 | -0.0000139 to 0.0000069 | -0.0000142 to 0.0000092 | -0.0001056 to 0.0001481 |
| day/outside/lt1500 | archived-stack_contact | 0.0001468 | -0.0000392 to 0.0004033 | -0.0000457 to 0.0003903 | -0.0000526 to 0.0025114 |
| day/outside/lt1500 | physical-stack_contact | 0.0003846 | 0.0000449 to 0.0008514 | 0.0000729 to 0.0007544 | -0.0000041 to 0.0047613 |
| day/outside/lt1500 | contact-stack_contact | 0.0001496 | -0.0000384 to 0.0004131 | -0.0000420 to 0.0004001 | -0.0000337 to 0.0023761 |
| day/outside/lt1500 | physical-stack_frequency | 0.0003223 | 0.0000491 to 0.0007380 | 0.0001028 to 0.0006193 | 0.0000501 to 0.0024745 |
| day/outside/lt1500 | grouped-frequency | -0.0000267 | -0.0000920 to 0.0000290 | -0.0000880 to 0.0000334 | -0.0014424 to 0.0003849 |
| day/outside/lt1500 | stack_grouped-stack_frequency | -0.0000438 | -0.0001081 to 0.0000123 | -0.0001070 to 0.0000145 | -0.0013113 to 0.0003822 |
| day/outside/lt1500 | contact-frequency | 0.0000250 | -0.0000918 to 0.0001416 | -0.0000914 to 0.0001310 | -0.0025869 to 0.0008121 |
| day/outside/lt1500 | contact-w50 | -0.0000256 | -0.0000973 to 0.0000323 | -0.0000994 to 0.0000404 | -0.0014119 to 0.0001679 |
| day/outside/lt1500 | contact-w200 | -0.0000117 | -0.0001016 to 0.0000814 | -0.0000999 to 0.0000655 | -0.0016727 to 0.0006760 |
| day/outside/lt1500 | contact-w400 | -0.0000395 | -0.0001049 to 0.0000088 | -0.0000883 to 0.0000060 | -0.0014101 to -0.0000760 |
| day/regional/all | archived-contact | 0.0000014 | -0.0000032 to 0.0000068 | -0.0000031 to 0.0000066 | -0.0000350 to 0.0000017 |
| day/regional/all | archived-stack_contact | -0.0000132 | -0.0000789 to 0.0000603 | -0.0000722 to 0.0000539 | -0.0003998 to 0.0001421 |
| day/regional/all | physical-stack_contact | 0.0000645 | -0.0000155 to 0.0001455 | -0.0000343 to 0.0001613 | 0.0003018 to 0.0015121 |
| day/regional/all | contact-stack_contact | -0.0000146 | -0.0000794 to 0.0000591 | -0.0000736 to 0.0000518 | -0.0003868 to 0.0001568 |
| day/regional/all | physical-stack_frequency | 0.0001152 | 0.0000470 to 0.0001866 | 0.0000394 to 0.0001958 | 0.0004831 to 0.0015455 |
| day/regional/all | grouped-frequency | 0.0000292 | 0.0000056 to 0.0000533 | 0.0000019 to 0.0000628 | -0.0002120 to 0.0002453 |
| day/regional/all | stack_grouped-stack_frequency | 0.0000225 | -0.0000078 to 0.0000525 | -0.0000084 to 0.0000583 | -0.0002253 to 0.0002466 |
| day/regional/all | contact-frequency | 0.0000467 | -0.0000052 to 0.0000977 | -0.0000059 to 0.0001087 | -0.0002729 to 0.0003941 |
| day/regional/all | contact-w50 | 0.0000141 | -0.0000066 to 0.0000387 | -0.0000052 to 0.0000335 | -0.0000020 to 0.0004888 |
| day/regional/all | contact-w200 | 0.0000212 | -0.0000030 to 0.0000477 | 0.0000039 to 0.0000394 | 0.0000146 to 0.0004189 |
| day/regional/all | contact-w400 | 0.0000159 | -0.0000056 to 0.0000400 | -0.0000082 to 0.0000413 | -0.0000083 to 0.0002949 |
| day/regional/lt1500 | archived-contact | 0.0000015 | -0.0000035 to 0.0000066 | -0.0000031 to 0.0000066 | -0.0000346 to 0.0000034 |
| day/regional/lt1500 | archived-stack_contact | -0.0000135 | -0.0000804 to 0.0000612 | -0.0000730 to 0.0000542 | -0.0004032 to 0.0001560 |
| day/regional/lt1500 | physical-stack_contact | 0.0000650 | -0.0000200 to 0.0001525 | -0.0000346 to 0.0001626 | 0.0002472 to 0.0015591 |
| day/regional/lt1500 | contact-stack_contact | -0.0000149 | -0.0000817 to 0.0000601 | -0.0000742 to 0.0000520 | -0.0003895 to 0.0001682 |
| day/regional/lt1500 | physical-stack_frequency | 0.0001160 | 0.0000436 to 0.0001901 | 0.0000396 to 0.0001968 | 0.0004472 to 0.0016067 |
| day/regional/lt1500 | grouped-frequency | 0.0000293 | 0.0000053 to 0.0000530 | 0.0000018 to 0.0000630 | -0.0002257 to 0.0002412 |
| day/regional/lt1500 | stack_grouped-stack_frequency | 0.0000225 | -0.0000070 to 0.0000523 | -0.0000085 to 0.0000587 | -0.0002404 to 0.0002523 |
| day/regional/lt1500 | contact-frequency | 0.0000468 | -0.0000103 to 0.0000985 | -0.0000061 to 0.0001092 | -0.0002777 to 0.0003853 |
| day/regional/lt1500 | contact-w50 | 0.0000143 | -0.0000070 to 0.0000391 | -0.0000052 to 0.0000338 | -0.0000266 to 0.0004898 |
| day/regional/lt1500 | contact-w200 | 0.0000214 | -0.0000021 to 0.0000495 | 0.0000039 to 0.0000397 | -0.0000034 to 0.0004217 |
| day/regional/lt1500 | contact-w400 | 0.0000161 | -0.0000068 to 0.0000404 | -0.0000082 to 0.0000416 | -0.0000136 to 0.0002966 |
