# Japan annual fog transfer test (2024 and partial 2025)

[Surface reports](annual_isd.py) use NOAA Global Hourly FM-15 METARs nearest the hour (±10 min) with FG/FZFG and visibility <1 km. Nonfog reports require visibility ≥1 km and no fog-like code. No imputation. [ERA5](annual_env.py) samples every calendar day in JST at 03, 09, 15 and 21. Day = 09/15, night = 03/21, fixed clock definitions. Reanalysis may assimilate station weather, so this measures retrospective agreement. It is not an operational forecast.

[Terrain](annual_terrain.py) and [matching](annual_match.py) implement the Hokkaido rules using 90 m DEM, wind direction rounded to 1 degree and a land mask. Require 2 m dewpoint depression ≤2 K and low cloud fraction ≥0.50. Formation filter also requires at least one of

- Valley conditions at or before 09 JST with speed ≤3 m/s, depression ≥10 m below the median terrain at 3 km, and a 975 hPa inversion above ground or boundary layer ≤200 m.
- Marine inflow with speed ≥2 m/s and ≥50% sea across 1–80 km upwind.
- Orographic flow with speed ≥2 m/s and rise ≥30 m relative to mean heights 1–5 km upstream.

[Evaluation](annual_score.py) compares these fixed rules using balanced accuracy. Separate day/night logistic regressions use log-transformed dewpoint depression, low cloud fraction, squares and interaction. The extension adds three formation indicators and their conjunctions with the fixed humidity rule. Standardization and fitting use 2024 reports outside the entire test block. Data files are UTC annual files filtered to the same JST year, so the first local 03 slot is absent. NOAA 2025 data stop in August. For the secondary 2025 panel use 130 observations over ≥7 months and reuse 2024 fit and terrain. The annual label in that panel denotes all available hours, not a full year. Annual results combine the two sets of held-out predictions. Average precision (AP) measures event discrimination. Spearman rho compares observed and predicted station frequencies using 2024 stations with ≥200 reports across ≥10 months per panel. Additional single-hour ranks check sampling. Constant ranks and undefined metrics are excluded pairwise.

Blocks are broad geographic windows, not administrative divisions. Hokkaido (≥41.35°N) is excluded from the external summary. Remaining blocks in order are north (≥37.5°N), southern islands (<30°N), and longitude bands below 132°, 132–136°, 136–139°, ≥139°. Equal-weight regional differences use 10,000 paired region resamples. Few regions limit precision. No causal fog-type labels are available.

## External transfer findings

2024 covered 105 stations on 362 dates nationally. Outside Hokkaido, 100,925 labels included 270 positives. Daytime regional mean rho rose from .086 to .418 (5/6 regions, paired region bootstrap difference .096 to .563). Night rose from .198 to .201. Mean AP changed from .083 to .056 by day and .055 to .072 by night. No AP difference excluded zero. The hard filter reduced balanced accuracy and missed many events. The 2025 external set through August 25 had 67,512 reports and 228 positives. Daytime rho rose from .042 to .325 (5/6, difference .119 to .427). Only six regions, repeated sites and station reporting schedules limit generalization. Sites in the airport network do not establish fine-scale accuracy on mountain slopes.

[Main run](https://github.com/zuizui0223/kiri/actions/runs/50556702125) · [2024](results/japan_fog_2024.csv) · [2025 partial](results/japan_fog_2025.csv). The External rows pool all stations and differ from equal-region means. Bootstrap summaries and single-hour sensitivity follow. Raw replay requires the artifacts referenced by the workflow before they expire. For 2025 upstream scripts see commits 99eb34b79fd1cd3800cbeb1854997d51d922606c (ISD) and d4620b8a15bc98d794c1de195b48e9ad004a9943 (ERA5).

[One-at-a-time run](https://github.com/zuizui0223/kiri/actions/runs/50556941811) · [Regional details](results/annual_ablation.csv). Orographic flow alone recovered most of the daytime rank gain. The valley rule never activated outside Hokkaido and remains untested. Training can still include Hokkaido. Mechanism candidates are correlated, so this is not causal attribution.

```
FLAGS 24 day [0, 0]
FLAGS 24 night [0, 0]
FLAGS 25 day [0, 0]
FLAGS 25 night [0, 0]
                               rho        AP
year period model                           
24   day    add_marine    0.123922  0.076257
            add_mountain  0.392836  0.065665
            add_valley    0.085540  0.083352
            base          0.085540  0.083352
            plus          0.417768  0.055861
     night  add_marine    0.211525  0.052289
            add_mountain  0.191921  0.075837
            add_valley    0.197956  0.054783
            base          0.197956  0.054783
            plus          0.200744  0.071822
25   day    add_marine    0.055686  0.047340
            add_mountain  0.327364  0.100077
            add_valley    0.041647  0.061876
            base          0.041647  0.061876
            plus          0.325256  0.095997
     night  add_marine    0.216206  0.071407
            add_mountain  0.339016  0.091724
            add_valley    0.224171  0.077486
            base          0.224171  0.077486
            plus          0.301703  0.096022

stations 105 2024-01-01 2024-12-31 362
DELTA day base AP 6 0.08335 0.05586 3 [-0.08713198  0.02462839]
DELTA day base rho 6 0.08554 0.41777 5 [0.09581492 0.5631197 ]
DELTA day humid BA 6 0.72431 0.61372 1 [-0.17173889 -0.05184934]
DELTA day humid rho 6 -0.02522 0.29483 5 [0.09216313 0.52886212]
DELTA night base AP 6 0.05478 0.07182 2 [-0.00703332  0.05102606]
DELTA night base rho 6 0.19796 0.20074 3 [-0.18494049  0.16908997]
DELTA night humid BA 6 0.75227 0.57813 1 [-0.21918462 -0.09942833]
DELTA night humid rho 6 0.11675 0.17985 3 [-0.2386379   0.31938148]
DELTA annual base AP 6 0.04562 0.05551 4 [-0.0048619  0.0252907]
DELTA annual base rho 6 0.05601 0.29185 4 [-0.0318284   0.49095129]
DELTA annual humid BA 6 0.73019 0.59579 1 [-0.18479213 -0.07113575]
DELTA annual humid rho 6 -0.0066 0.26459 4 [0.0417891  0.49625257]
SINGLE 3 6 [0.30520724 0.25697856]
SINGLE 9 6 [0.14293756 0.36028864]
SINGLE 15 6 [-0.17611071  0.25901778]
SINGLE 21 6 [0.13192919 0.22331328]
stations 104 2025-01-01 2025-08-25 237
DELTA day base AP 6 0.06188 0.096 4 [-0.00537909  0.07632527]
DELTA day base rho 6 0.04165 0.32526 5 [0.11949858 0.42716312]
DELTA day humid BA 6 0.73429 0.64302 1 [-0.15031489 -0.03754448]
DELTA day humid rho 6 0.03241 0.18169 4 [-0.20516428  0.46334138]
DELTA night base AP 6 0.07749 0.09602 4 [-0.00470304  0.04654868]
DELTA night base rho 6 0.22417 0.3017 5 [-0.04112628  0.17206626]
DELTA night humid BA 6 0.74754 0.58939 2 [-0.25645071 -0.05171242]
DELTA night humid rho 6 0.20416 0.28903 3 [-0.21361768  0.49762227]
DELTA annual base AP 6 0.05972 0.07673 5 [-0.00177322  0.04714177]
DELTA annual base rho 6 0.07323 0.42178 5 [0.15009842 0.52210147]
DELTA annual humid BA 6 0.75081 0.61559 1 [-0.20765935 -0.06278682]
DELTA annual humid rho 6 0.0722 0.31814 3 [-0.17843202  0.69048024]
SINGLE 3 6 [0.49194502 0.41782666]
SINGLE 9 6 [0.04456305 0.22932209]
SINGLE 15 6 [-0.01671804  0.26687207]
SINGLE 21 5 [0.01155349 0.27675985]
```
