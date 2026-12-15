# Kiri | Where the station stack fails to transfer

[Design](FOG_TRANSFER_DESIGN.md) · [Retraining](https://github.com/zuizui0223/kiri/actions/runs/49462041631) · [Archived stack replay](https://github.com/zuizui0223/kiri/actions/runs/49462306721) · [Data](evidence/fog_transfer.json)

## Outside night

Two stations contributed 85.9% of net excess Brier loss over physical using the archived stack, and 82.3% after retraining. They account for 175/6024 rows. Their mean ERA5 lowest model level minus station elevations were −672 and −785 m. All 175 rows triggered the six-variable fallback. Both stations are below 1,500 m. One has mapped water within about 25 km, the other does not. These selected cases do not establish causality. Archived stack Brier excess after excluding the two sites was 0.0002412.

| Station | Elevation m | Fog reports | Archived stack mean | Physical mean |
|---|---:|---:|---:|---:|
| 98328099999 | 1295.7 | 2/71 | 14.45% | 4.36% |
| 96207099999 | 782 | 0/104 | 12.14% | 4.35% |

In 190 archived predictions of at least 10%, mean predicted probability reached 27.22% versus 16/190 observed. Of the six-variable fallback cases, 21/3233 had fog. Among retained stack cases 41/2791 had fog. Fallback improves Brier and station RMSE over the archived stack in both paired spatial intervals, but costs AUC and does not establish a night gain over physical. Outside day Brier and station RMSE improved over physical. Weather and terrain recalibration improved night Brier over the refitted stack but made day Brier worse.

## Audit

Use archived scores for the historical comparison. The refitted stack differed by up to 0.04988 at night and matched the previous stack by day. The cause of this training variability remains unresolved. These are repeat evaluations on the same records. The regional year is 2020 and outside year is 2023. No claim of independent replication or global cloud immersion validation.

JSON slice entries are flagged group then complement, with n, sites, fog, physical mean, stack mean, and contribution to panel excess Brier. Top rows prepend station and elevation. Drop removes 1, 3 or 5 worst sites. Archived checks use n, sites, fog, stack mean, physical mean, stack excess and fallback excess within group. Water is an approximate 1 km grid search within 25 km with global-land-mask 1.0.0, including inland waters. Shares are fractions of net excess, so can exceed one when other sites offset losses. Offset switch entries give switched n, sites, fog, and excess over physical excluding the influential pair.

## Exploratory vertical rule

[Post hoc replay](https://github.com/zuizui0223/kiri/actions/runs/49462428684) replaces archived stack probabilities by physical if the lowest model level lies more than 250, 500 or 750 m below the station. The 500 m example affects 335 night records across four outside stations. Night AUC reaches 0.8583 with Brier 0.010154 versus 0.010145 for physical. Outside day Brier drops to 0.007636 versus 0.007989. Thresholds were proposed after inspecting influential stations. Freeze before evaluating untouched data. Do not choose a production threshold from these results.

In tables data denotes refitted models, audit and offset use archived stack predictions. Fallback is the six-variable rule. Below models use the indicated distance in m.

## Scores

| Run | Region | Model | Brier | Site RMSE | AUC | AP |
|---|---|---|---:|---:|---:|---:|
| dataday | outside | physical | 0.0079890 | 0.0203995 | 0.7631977 | 0.0580347 |
| dataday | outside | contact | 0.0089100 | 0.0357746 | 0.8819433 | 0.0537095 |
| dataday | outside | stack_contact | 0.0081709 | 0.0274383 | 0.8899935 | 0.0863015 |
| dataday | outside | terrain | 0.0094088 | 0.0416167 | 0.8956860 | 0.0583060 |
| dataday | outside | context | 0.0095006 | 0.0418121 | 0.8998996 | 0.0539461 |
| dataday | outside | fallback | 0.0076019 | 0.0178689 | 0.8434503 | 0.1533865 |
| dataday | regional | physical | 0.0047902 | 0.0112808 | 0.7599400 | 0.0320139 |
| dataday | regional | contact | 0.0047111 | 0.0103015 | 0.9137069 | 0.0466105 |
| dataday | regional | stack_contact | 0.0047257 | 0.0103834 | 0.9304631 | 0.0534413 |
| dataday | regional | terrain | 0.0047131 | 0.0103323 | 0.9283270 | 0.0552054 |
| dataday | regional | context | 0.0046547 | 0.0102396 | 0.9362205 | 0.0691264 |
| dataday | regional | fallback | 0.0047192 | 0.0103759 | 0.9353152 | 0.0549603 |
| datanight | outside | physical | 0.0101451 | 0.0291347 | 0.7231593 | 0.0421741 |
| datanight | outside | contact | 0.0107999 | 0.0345870 | 0.8299851 | 0.0528518 |
| datanight | outside | stack_contact | 0.0118529 | 0.0367925 | 0.8459464 | 0.0609875 |
| datanight | outside | terrain | 0.0113886 | 0.0346262 | 0.8376952 | 0.0586646 |
| datanight | outside | context | 0.0108763 | 0.0323631 | 0.8360747 | 0.0640956 |
| datanight | outside | fallback | 0.0101022 | 0.0299275 | 0.7797922 | 0.0725786 |
| datanight | regional | physical | 0.0091343 | 0.0139535 | 0.7693488 | 0.1054384 |
| datanight | regional | contact | 0.0087799 | 0.0122505 | 0.9206813 | 0.1723412 |
| datanight | regional | stack_contact | 0.0084713 | 0.0125370 | 0.9294731 | 0.2146287 |
| datanight | regional | terrain | 0.0084535 | 0.0124553 | 0.9307561 | 0.2152095 |
| datanight | regional | context | 0.0084244 | 0.0124332 | 0.9279569 | 0.2130405 |
| datanight | regional | fallback | 0.0084715 | 0.0124509 | 0.9341979 | 0.2144020 |
| auditday | outside | stack_contact | 0.0081709 | 0.0274383 | 0.8899935 | 0.0863015 |
| auditday | outside | physical | 0.0079890 | 0.0203995 | 0.7631977 | 0.0580347 |
| auditday | outside | fallback | 0.0076019 | 0.0178689 | 0.8434503 | 0.1533865 |
| auditday | regional | stack_contact | 0.0047257 | 0.0103834 | 0.9304631 | 0.0534413 |
| auditday | regional | physical | 0.0047902 | 0.0112808 | 0.7599400 | 0.0320139 |
| auditday | regional | fallback | 0.0047192 | 0.0103759 | 0.9353152 | 0.0549603 |
| auditnight | outside | stack_contact | 0.0118047 | 0.0362245 | 0.8463711 | 0.0610072 |
| auditnight | outside | physical | 0.0101451 | 0.0291347 | 0.7231593 | 0.0421741 |
| auditnight | outside | fallback | 0.0101152 | 0.0298979 | 0.7802927 | 0.0725988 |
| auditnight | regional | stack_contact | 0.0084702 | 0.0125209 | 0.9291349 | 0.2122877 |
| auditnight | regional | physical | 0.0091343 | 0.0139535 | 0.7693488 | 0.1054384 |
| auditnight | regional | fallback | 0.0084716 | 0.0124350 | 0.9339850 | 0.2119209 |
| offsetday | outside | stack_contact | 0.0081709 | 0.0274383 | 0.8899935 | 0.0863015 |
| offsetday | outside | physical | 0.0079890 | 0.0203995 | 0.7631977 | 0.0580347 |
| offsetday | outside | fallback | 0.0076019 | 0.0178689 | 0.8434503 | 0.1533865 |
| offsetday | outside | below250 | 0.0076352 | 0.0180091 | 0.8886380 | 0.1416457 |
| offsetday | outside | below500 | 0.0076358 | 0.0180073 | 0.8896253 | 0.1417952 |
| offsetday | outside | below750 | 0.0076311 | 0.0182346 | 0.8966243 | 0.1427700 |
| offsetday | regional | stack_contact | 0.0047257 | 0.0103834 | 0.9304631 | 0.0534413 |
| offsetday | regional | physical | 0.0047902 | 0.0112808 | 0.7599400 | 0.0320139 |
| offsetday | regional | fallback | 0.0047192 | 0.0103759 | 0.9353152 | 0.0549603 |
| offsetday | regional | below250 | 0.0047257 | 0.0103834 | 0.9304631 | 0.0534413 |
| offsetday | regional | below500 | 0.0047257 | 0.0103834 | 0.9304631 | 0.0534413 |
| offsetday | regional | below750 | 0.0047257 | 0.0103834 | 0.9304631 | 0.0534413 |
| offsetnight | outside | stack_contact | 0.0118047 | 0.0362245 | 0.8463711 | 0.0610072 |
| offsetnight | outside | physical | 0.0101451 | 0.0291347 | 0.7231593 | 0.0421741 |
| offsetnight | outside | fallback | 0.0101152 | 0.0298979 | 0.7802927 | 0.0725988 |
| offsetnight | outside | below250 | 0.0101525 | 0.0297665 | 0.8566080 | 0.0801626 |
| offsetnight | outside | below500 | 0.0101542 | 0.0297488 | 0.8582988 | 0.0802209 |
| offsetnight | outside | below750 | 0.0109871 | 0.0332176 | 0.8506428 | 0.0739277 |
| offsetnight | regional | stack_contact | 0.0084702 | 0.0125209 | 0.9291349 | 0.2122877 |
| offsetnight | regional | physical | 0.0091343 | 0.0139535 | 0.7693488 | 0.1054384 |
| offsetnight | regional | fallback | 0.0084716 | 0.0124350 | 0.9339850 | 0.2119209 |
| offsetnight | regional | below250 | 0.0084702 | 0.0125209 | 0.9291349 | 0.2122877 |
| offsetnight | regional | below500 | 0.0084702 | 0.0125209 | 0.9291349 | 0.2122877 |
| offsetnight | regional | below750 | 0.0084702 | 0.0125209 | 0.9291349 | 0.2122877 |

## Paired gains

First loss minus second. Positive favors the second model. 95% percentile intervals from 2,000 spatial or UTC day draws separately. Spatial draws resample two-degree blocks. Inference is conditional on fitted scores, without multiplicity adjustment.

| Run | Region | Comparison | Brier gain | Spatial interval | Date interval | Spatial RMSE interval |
|---|---|---|---:|---|---|---|
| dataday | outside | physical-stack_contact | -0.0001818 | -0.0015302 to 0.0006750 | -0.0004778 to 0.0001596 | -0.0232122 to 0.0042390 |
| dataday | outside | physical-terrain | -0.0014197 | -0.0050423 to 0.0004666 | -0.0017428 to -0.0010817 | -0.0508776 to 0.0032710 |
| dataday | outside | physical-context | -0.0015115 | -0.0050068 to 0.0003956 | -0.0018666 to -0.0011264 | -0.0498232 to 0.0026549 |
| dataday | outside | physical-fallback | 0.0003871 | 0.0000288 to 0.0008722 | 0.0001084 to 0.0007223 | 0.0004078 to 0.0046981 |
| dataday | outside | stack_contact-terrain | -0.0012379 | -0.0036663 to 0.0000307 | -0.0014655 to -0.0009756 | -0.0276993 to 0.0013327 |
| dataday | outside | stack_contact-context | -0.0013297 | -0.0037421 to -0.0000199 | -0.0016210 to -0.0010283 | -0.0274895 to 0.0008291 |
| dataday | outside | stack_contact-fallback | 0.0005690 | -0.0000358 to 0.0017881 | 0.0004234 to 0.0007206 | -0.0001964 to 0.0255126 |
| dataday | regional | physical-stack_contact | 0.0000645 | -0.0000155 to 0.0001455 | -0.0000343 to 0.0001613 | 0.0003018 to 0.0015121 |
| dataday | regional | physical-terrain | 0.0000771 | 0.0000099 to 0.0001516 | -0.0000022 to 0.0001506 | 0.0003464 to 0.0015527 |
| dataday | regional | physical-context | 0.0001355 | 0.0000482 to 0.0002479 | 0.0000485 to 0.0002241 | 0.0003585 to 0.0017276 |
| dataday | regional | physical-fallback | 0.0000710 | -0.0000109 to 0.0001540 | -0.0000297 to 0.0001727 | 0.0003103 to 0.0015055 |
| dataday | regional | stack_contact-terrain | 0.0000126 | -0.0000207 to 0.0000453 | -0.0000159 to 0.0000400 | -0.0001804 to 0.0002428 |
| dataday | regional | stack_contact-context | 0.0000710 | 0.0000131 to 0.0001431 | 0.0000344 to 0.0001135 | -0.0002258 to 0.0004710 |
| dataday | regional | stack_contact-fallback | 0.0000065 | -0.0000026 to 0.0000208 | -0.0000051 to 0.0000196 | -0.0000648 to 0.0000882 |
| datanight | outside | physical-stack_contact | -0.0017078 | -0.0039149 to -0.0000152 | -0.0026047 to -0.0009050 | -0.0145825 to -0.0014687 |
| datanight | outside | physical-terrain | -0.0012434 | -0.0027874 to -0.0000651 | -0.0019931 to -0.0006026 | -0.0095613 to -0.0017067 |
| datanight | outside | physical-context | -0.0007312 | -0.0017503 to 0.0001048 | -0.0012869 to -0.0002037 | -0.0058398 to -0.0006048 |
| datanight | outside | physical-fallback | 0.0000429 | -0.0003357 to 0.0004870 | -0.0002784 to 0.0003744 | -0.0023798 to 0.0018319 |
| datanight | outside | stack_contact-terrain | 0.0004644 | -0.0001685 to 0.0012431 | 0.0002335 to 0.0007119 | -0.0008375 to 0.0056333 |
| datanight | outside | stack_contact-context | 0.0009766 | -0.0001181 to 0.0023437 | 0.0004487 to 0.0015014 | -0.0005309 to 0.0100022 |
| datanight | outside | stack_contact-fallback | 0.0017508 | 0.0001376 to 0.0038622 | 0.0010117 to 0.0026115 | 0.0009617 to 0.0148216 |
| datanight | regional | physical-stack_contact | 0.0006630 | 0.0002769 to 0.0010867 | 0.0001735 to 0.0013991 | 0.0004875 to 0.0026322 |
| datanight | regional | physical-terrain | 0.0006808 | 0.0002854 to 0.0011038 | 0.0001750 to 0.0014526 | 0.0005519 to 0.0027105 |
| datanight | regional | physical-context | 0.0007099 | 0.0003208 to 0.0011586 | 0.0001867 to 0.0016144 | 0.0004103 to 0.0029049 |
| datanight | regional | physical-fallback | 0.0006628 | 0.0002748 to 0.0010862 | 0.0001710 to 0.0013949 | 0.0005965 to 0.0026682 |
| datanight | regional | stack_contact-terrain | 0.0000177 | -0.0000170 to 0.0000490 | -0.0000150 to 0.0000588 | -0.0000780 to 0.0002307 |
| datanight | regional | stack_contact-context | 0.0000469 | -0.0001287 to 0.0001987 | -0.0001603 to 0.0002766 | -0.0003662 to 0.0005374 |
| datanight | regional | stack_contact-fallback | -0.0000003 | -0.0000096 to 0.0000105 | -0.0000147 to 0.0000189 | -0.0000971 to 0.0003333 |
| auditday | outside | physical-stack_contact | -0.0001818 | -0.0015302 to 0.0006750 | -0.0004778 to 0.0001596 | -0.0232122 to 0.0042390 |
| auditday | outside | physical-fallback | 0.0003871 | 0.0000288 to 0.0008722 | 0.0001084 to 0.0007223 | 0.0004078 to 0.0046981 |
| auditday | outside | stack_contact-fallback | 0.0005690 | -0.0000358 to 0.0017881 | 0.0004234 to 0.0007206 | -0.0001964 to 0.0255126 |
| auditday | regional | physical-stack_contact | 0.0000645 | -0.0000155 to 0.0001455 | -0.0000343 to 0.0001613 | 0.0003018 to 0.0015121 |
| auditday | regional | physical-fallback | 0.0000710 | -0.0000109 to 0.0001540 | -0.0000297 to 0.0001727 | 0.0003103 to 0.0015055 |
| auditday | regional | stack_contact-fallback | 0.0000065 | -0.0000026 to 0.0000208 | -0.0000051 to 0.0000196 | -0.0000648 to 0.0000882 |
| auditnight | outside | physical-stack_contact | -0.0016596 | -0.0038955 to 0.0000368 | -0.0025419 to -0.0008796 | -0.0136826 to -0.0012471 |
| auditnight | outside | physical-fallback | 0.0000299 | -0.0003688 to 0.0004776 | -0.0002993 to 0.0003728 | -0.0022999 to 0.0017951 |
| auditnight | outside | stack_contact-fallback | 0.0016895 | 0.0001061 to 0.0038293 | 0.0009828 to 0.0025230 | 0.0006886 to 0.0140454 |
| auditnight | regional | physical-stack_contact | 0.0006641 | 0.0002799 to 0.0010854 | 0.0001721 to 0.0014003 | 0.0005242 to 0.0026270 |
| auditnight | regional | physical-fallback | 0.0006627 | 0.0002761 to 0.0010839 | 0.0001699 to 0.0013946 | 0.0006104 to 0.0026620 |
| auditnight | regional | stack_contact-fallback | -0.0000014 | -0.0000102 to 0.0000081 | -0.0000158 to 0.0000168 | -0.0000973 to 0.0003327 |
| offsetday | outside | physical-stack_contact | -0.0001818 | -0.0015302 to 0.0006750 | -0.0004778 to 0.0001596 | -0.0232122 to 0.0042390 |
| offsetday | outside | physical-fallback | 0.0003871 | 0.0000288 to 0.0008722 | 0.0001084 to 0.0007223 | 0.0004078 to 0.0046981 |
| offsetday | outside | physical-below250 | 0.0003538 | 0.0000381 to 0.0007767 | 0.0000579 to 0.0006972 | 0.0002006 to 0.0046548 |
| offsetday | outside | physical-below500 | 0.0003533 | 0.0000371 to 0.0007762 | 0.0000569 to 0.0006974 | 0.0002043 to 0.0046548 |
| offsetday | outside | physical-below750 | 0.0003579 | 0.0000367 to 0.0007790 | 0.0000623 to 0.0007104 | -0.0000533 to 0.0045718 |
| offsetday | outside | stack_contact-fallback | 0.0005690 | -0.0000358 to 0.0017881 | 0.0004234 to 0.0007206 | -0.0001964 to 0.0255126 |
| offsetday | outside | stack_contact-below250 | 0.0005356 | -0.0000338 to 0.0017388 | 0.0004098 to 0.0006608 | -0.0002782 to 0.0257275 |
| offsetday | outside | stack_contact-below500 | 0.0005351 | -0.0000341 to 0.0017388 | 0.0004093 to 0.0006596 | -0.0002762 to 0.0257302 |
| offsetday | outside | stack_contact-below750 | 0.0005397 | -0.0000211 to 0.0017448 | 0.0004143 to 0.0006681 | -0.0003433 to 0.0254903 |
| offsetday | regional | physical-stack_contact | 0.0000645 | -0.0000155 to 0.0001455 | -0.0000343 to 0.0001613 | 0.0003018 to 0.0015121 |
| offsetday | regional | physical-fallback | 0.0000710 | -0.0000109 to 0.0001540 | -0.0000297 to 0.0001727 | 0.0003103 to 0.0015055 |
| offsetday | regional | physical-below250 | 0.0000645 | -0.0000155 to 0.0001455 | -0.0000343 to 0.0001613 | 0.0003018 to 0.0015121 |
| offsetday | regional | physical-below500 | 0.0000645 | -0.0000155 to 0.0001455 | -0.0000343 to 0.0001613 | 0.0003018 to 0.0015121 |
| offsetday | regional | physical-below750 | 0.0000645 | -0.0000155 to 0.0001455 | -0.0000343 to 0.0001613 | 0.0003018 to 0.0015121 |
| offsetday | regional | stack_contact-fallback | 0.0000065 | -0.0000026 to 0.0000208 | -0.0000051 to 0.0000196 | -0.0000648 to 0.0000882 |
| offsetday | regional | stack_contact-below250 | 0.0000000 | 0.0000000 to 0.0000000 | 0.0000000 to 0.0000000 | 0.0000000 to 0.0000000 |
| offsetday | regional | stack_contact-below500 | 0.0000000 | 0.0000000 to 0.0000000 | 0.0000000 to 0.0000000 | 0.0000000 to 0.0000000 |
| offsetday | regional | stack_contact-below750 | 0.0000000 | 0.0000000 to 0.0000000 | 0.0000000 to 0.0000000 | 0.0000000 to 0.0000000 |
| offsetnight | outside | physical-stack_contact | -0.0016596 | -0.0038955 to 0.0000368 | -0.0025419 to -0.0008796 | -0.0136826 to -0.0012471 |
| offsetnight | outside | physical-fallback | 0.0000299 | -0.0003688 to 0.0004776 | -0.0002993 to 0.0003728 | -0.0022999 to 0.0017951 |
| offsetnight | outside | physical-below250 | -0.0000073 | -0.0004621 to 0.0004736 | -0.0003873 to 0.0003553 | -0.0026291 to 0.0030649 |
| offsetnight | outside | physical-below500 | -0.0000091 | -0.0004638 to 0.0004735 | -0.0003881 to 0.0003554 | -0.0026159 to 0.0030745 |
| offsetnight | outside | physical-below750 | -0.0008420 | -0.0026350 to 0.0002504 | -0.0016859 to -0.0001681 | -0.0098870 to 0.0010816 |
| offsetnight | outside | stack_contact-fallback | 0.0016895 | 0.0001061 to 0.0038293 | 0.0009828 to 0.0025230 | 0.0006886 to 0.0140454 |
| offsetnight | outside | stack_contact-below250 | 0.0016522 | 0.0001038 to 0.0037862 | 0.0009634 to 0.0024460 | 0.0008579 to 0.0144942 |
| offsetnight | outside | stack_contact-below500 | 0.0016505 | 0.0001005 to 0.0037862 | 0.0009639 to 0.0024418 | 0.0008865 to 0.0145193 |
| offsetnight | outside | stack_contact-below750 | 0.0008176 | 0.0000000 to 0.0023849 | 0.0004798 to 0.0012360 | 0.0000000 to 0.0085225 |
| offsetnight | regional | physical-stack_contact | 0.0006641 | 0.0002799 to 0.0010854 | 0.0001721 to 0.0014003 | 0.0005242 to 0.0026270 |
| offsetnight | regional | physical-fallback | 0.0006627 | 0.0002761 to 0.0010839 | 0.0001699 to 0.0013946 | 0.0006104 to 0.0026620 |
| offsetnight | regional | physical-below250 | 0.0006641 | 0.0002799 to 0.0010854 | 0.0001721 to 0.0014003 | 0.0005242 to 0.0026270 |
| offsetnight | regional | physical-below500 | 0.0006641 | 0.0002799 to 0.0010854 | 0.0001721 to 0.0014003 | 0.0005242 to 0.0026270 |
| offsetnight | regional | physical-below750 | 0.0006641 | 0.0002799 to 0.0010854 | 0.0001721 to 0.0014003 | 0.0005242 to 0.0026270 |
| offsetnight | regional | stack_contact-fallback | -0.0000014 | -0.0000102 to 0.0000081 | -0.0000158 to 0.0000168 | -0.0000973 to 0.0003327 |
| offsetnight | regional | stack_contact-below250 | 0.0000000 | 0.0000000 to 0.0000000 | 0.0000000 to 0.0000000 | 0.0000000 to 0.0000000 |
| offsetnight | regional | stack_contact-below500 | 0.0000000 | 0.0000000 to 0.0000000 | 0.0000000 to 0.0000000 | 0.0000000 to 0.0000000 |
| offsetnight | regional | stack_contact-below750 | 0.0000000 | 0.0000000 to 0.0000000 | 0.0000000 to 0.0000000 | 0.0000000 to 0.0000000 |