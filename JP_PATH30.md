# Directional terrain and moisture transfer

Follow-up to [annual evaluation](JAPAN_FOG_ANNUAL.md). Same observations and splits. No outcomes in the held-out region enter fitting. All models train on 2024 only, by day and night. External results equally weight six non-Hokkaido blocks. The same sites were previously investigated, so this is exploratory. Airport data limit transfer to high summits.

- [Terrain](jp_path30.py) samples Copernicus GLO-30 at 100 m intervals on 72 bearings out to 5 km. Net rise relative to terrain 1–5 km upstream, cumulative positive rise toward station, and maximum ridge height above station are transformed using asinh(x/50 m).
- [Supply](jp_supply.py) averages specific humidity times the positive along-wind component of 10 m wind at 25, 50 and 75 km upstream, sampled from ERA5. This is a near-surface transport proxy. Local wind defines the straight ray. The test uses reanalysis, not operational forecasts.
- [Scoring](jp_path_score.py) retains the earlier dewpoint-depression and low cloud model (base), adds station height (elevation), or previous 90 m mountain indicator (prior) and all three candidates (all3). Prior controls replace rise with the all-direction mean (mean90) or rotate by 90 degrees (turn90) before applying the original thresholds.
- Weather adds log1p wind speed and transport, plus a transport interaction with humid low clouds. Actual adds directional terrain and interactions with humid low clouds and log1p transport. Turn rotates only terrain by 90 degrees. Mean uses direction-averaged terrain, retaining the same weather inputs. Path omits transport, its interactions and continuous speed. Thus the actual vs path contrast is not a pure transport effect.
- RMSE is within-region centered frequency error in percentage points. AP measures event discrimination. Regional bootstrap resamples six blocks with replacement, 10,000 times. Small samples and multiple comparisons limit interpretation.

## Findings

Actual improved day rho, RMSE and AP over all3 in both panels on average. The directional contrast did not reproduce against mean. In 2025 daytime, mean beat actual for rank in all six regions. Adding upstream flux to the wind and terrain model did not improve mean daytime ranks. Altitude alone improved ranks but greatly increased RMSE relative to base. At night, actual increased 2024 error. Keep these outputs experimental.

Additional controls after the first run include noSupply (path plus wind speed), local (substitute local specific humidity times wind speed for upwind transport), and Elev suffix (add DEM elevation). Summary DIFF lines give year, period, first and second model, mean rho difference, number of regions gaining rank and number gaining both rank and RMSE, then the bootstrap interval.

[Run](https://github.com/zuizui0223/kiri/actions/runs/50557305938) · [Region scores](results/jp_path30_scores.csv) · [DEM](https://github.com/zuizui0223/kiri/actions/runs/50557154890) · [Moisture](https://github.com/zuizui0223/kiri/actions/runs/50557187391). Replaying from upstream inputs requires unexpired Actions artifacts.

```
24 day                 rho     rmse       AP
model                                
actual      0.48191  0.34182  0.09942
actualElev  0.49096  0.36105  0.08865
all3        0.41777  0.40286  0.05586
base        0.08554  0.44521  0.08335
elevation   0.46256  0.87496  0.11581
local       0.50009  0.35095  0.09548
mean        0.48745  0.35558  0.12956
mean90      0.29791  0.43668  0.07315
meanElev    0.43257  0.39298  0.12196
noSupply    0.48983  0.33380  0.11044
path        0.47367  0.34394  0.10381
prior       0.39284  0.40477  0.06566
priorElev   0.47475  0.67549  0.06551
turn        0.50264  0.38726  0.09279
turn90      0.33490  0.41655  0.08052
weather     0.09888  0.44860  0.04966
DIFF 24 day prior mean90 0.0949 4 4 [-0.02652874  0.21229729]
DIFF 24 day prior turn90 0.0579 3 3 [-0.01946196  0.16273001]
DIFF 24 day actual mean -0.0055 2 2 [-0.04882584  0.04877003]
DIFF 24 day actual turn -0.0207 2 2 [-0.09273066  0.04729294]
DIFF 24 day actual prior 0.0891 4 3 [-0.04491702  0.25286278]
DIFF 24 day actual all3 0.0641 4 2 [-0.0419367   0.18598952]
DIFF 24 day actual path 0.0082 3 1 [-0.03704046  0.0505252 ]
DIFF 24 day actual local -0.0182 2 2 [-0.04014626  0.0042439 ]
DIFF 24 day actual noSupply -0.0079 2 0 [-0.04103433  0.02327848]
DIFF 24 day actualElev meanElev 0.0584 4 2 [-0.04330177  0.18938984]
DIFF 24 day priorElev elevation 0.0122 4 3 [-0.10455799  0.09203519]
24 night                 rho     rmse       AP
model                                
actual      0.31003  0.62859  0.07680
actualElev  0.33770  0.49936  0.07384
all3        0.20074  0.48660  0.07182
base        0.19796  0.46690  0.05478
elevation   0.24279  0.69978  0.06182
local       0.30751  0.63069  0.07548
mean        0.24740  0.71910  0.05942
mean90      0.18634  0.52311  0.06415
meanElev    0.31998  0.59030  0.07683
noSupply    0.30835  0.61741  0.07945
path        0.34206  0.60030  0.07811
prior       0.19192  0.47646  0.07584
priorElev   0.21186  0.67808  0.07525
turn        0.28787  0.58478  0.06267
turn90      0.18792  0.46084  0.06698
weather     0.22364  0.48807  0.05040
DIFF 24 night prior mean90 0.0056 4 3 [-0.12996057  0.11834352]
DIFF 24 night prior turn90 0.004 3 2 [-0.06222152  0.06294007]
DIFF 24 night actual mean 0.0626 5 3 [0.00568662 0.1273391 ]
DIFF 24 night actual turn 0.0222 3 2 [-0.07253481  0.10703836]
DIFF 24 night actual prior 0.1181 5 3 [0.01215458 0.27999427]
DIFF 24 night actual all3 0.1093 5 3 [0.0074194  0.27778593]
DIFF 24 night actual path -0.032 2 1 [-0.12347227  0.03229526]
DIFF 24 night actual local 0.0025 2 0 [-0.02565696  0.02727724]
DIFF 24 night actual noSupply 0.0017 2 1 [-0.02586033  0.02910632]
DIFF 24 night actualElev meanElev 0.0177 3 3 [-0.14660976  0.18572909]
DIFF 24 night priorElev elevation -0.0309 2 2 [-0.1803153   0.08126936]
25 day                 rho     rmse       AP
model                                
actual      0.44084  0.37888  0.13208
actualElev  0.47082  0.39375  0.12874
all3        0.32526  0.41595  0.09600
base        0.04165  0.42986  0.06188
elevation   0.43127  0.73678  0.10444
local       0.48000  0.38152  0.12308
mean        0.49890  0.35005  0.12713
mean90      0.18164  0.43751  0.08070
meanElev    0.43591  0.38428  0.12142
noSupply    0.45469  0.37845  0.12721
path        0.43283  0.38109  0.12576
prior       0.32736  0.41804  0.10008
priorElev   0.46824  0.61721  0.09775
turn        0.47766  0.37968  0.13950
turn90      0.30045  0.41089  0.11473
weather     0.11608  0.43318  0.07148
DIFF 25 day prior mean90 0.1457 5 3 [0.0458105  0.23315202]
DIFF 25 day prior turn90 0.0269 4 2 [-0.02243232  0.0761129 ]
DIFF 25 day actual mean -0.0581 0 0 [-0.08933664 -0.02783769]
DIFF 25 day actual turn -0.0368 1 0 [-0.08939048  0.03764286]
DIFF 25 day actual prior 0.1135 4 3 [-0.02754839  0.24965152]
DIFF 25 day actual all3 0.1156 3 3 [-0.01355852  0.24967945]
DIFF 25 day actual path 0.008 2 1 [-0.04627751  0.07958295]
DIFF 25 day actual local -0.0392 2 1 [-0.09229706  0.00311879]
DIFF 25 day actual noSupply -0.0139 2 1 [-0.0363718   0.01083944]
DIFF 25 day actualElev meanElev 0.0349 2 1 [-0.03001023  0.13786983]
DIFF 25 day priorElev elevation 0.037 4 2 [-0.04813748  0.1031451 ]
25 night                 rho     rmse       AP
model                                
actual      0.49408  0.51750  0.13223
actualElev  0.53303  0.42742  0.11814
all3        0.30170  0.52197  0.09602
base        0.22417  0.50911  0.07749
elevation   0.34581  0.68589  0.08754
local       0.48132  0.51938  0.13160
mean        0.47855  0.52469  0.08945
mean90      0.35179  0.55080  0.09872
meanElev    0.48040  0.38065  0.10865
noSupply    0.46652  0.52123  0.13286
path        0.50732  0.51860  0.12277
prior       0.33902  0.50870  0.09172
priorElev   0.33517  0.66589  0.09518
turn        0.42146  0.50204  0.10060
turn90      0.38835  0.48997  0.07835
weather     0.21953  0.51073  0.07800
DIFF 25 night prior mean90 -0.0128 2 2 [-0.15608225  0.12607083]
DIFF 25 night prior turn90 -0.0493 2 0 [-0.16691454  0.04576599]
DIFF 25 night actual mean 0.0155 4 3 [-0.16181567  0.17518706]
DIFF 25 night actual turn 0.0726 3 1 [0.00492373 0.19571147]
DIFF 25 night actual prior 0.1551 4 2 [0.01801357 0.28803298]
DIFF 25 night actual all3 0.1924 5 3 [0.05705991 0.30385655]
DIFF 25 night actual path -0.0132 2 2 [-0.05931776  0.03153114]
DIFF 25 night actual local 0.0128 3 2 [0.00147712 0.02819796]
DIFF 25 night actual noSupply 0.0276 3 3 [-0.00898374  0.05985068]
DIFF 25 night actualElev meanElev 0.0526 3 1 [-0.02940729  0.15330563]
DIFF 25 night priorElev elevation -0.0106 3 3 [-0.17638901  0.14114565]

```
