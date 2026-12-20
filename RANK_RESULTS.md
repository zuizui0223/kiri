# Daytime MCI reallocation by surface saturation rank

[Locked protocol](RANK_PLAN.md) · [Baseline](https://github.com/zuizui0223/kiri/actions/runs/50560903647) · [Extraction](https://github.com/zuizui0223/kiri/actions/runs/50561001479) · [Evaluation](https://github.com/zuizui0223/kiri/actions/runs/50561280483) · [Replay](https://github.com/zuizui0223/kiri/actions/runs/50561380686)

**No general improvement.** Leave the product unchanged. The largest absolute change in the station mean was 1.39 × 10⁻¹⁷ in fractional units. All daytime distributions matched exactly after sorting, and each night prediction was identical.

Excluded 1,541 earlier candidates with a 10 km buffer in this saturation series. Other projects can overlap. Of 1,215 candidates across the new search, 685 had paired observations and terrain inputs. The acquisition logs recorded 39 unavailable or unreadable station-years across 30 sites. Missing observations were excluded. Terrain and elevation filters left 227 sites, of which 210 formed 32 eligible windows. The nearest previous site was about 14.6 km from the filtered pool. Four windows had no observed rank variation per period.

|Metric|MCI|Reallocated|Change (95% paired bootstrap interval)|
|---|---:|---:|---:|
|Day centered RMSE (pp)|1.852|1.905|+0.053 (−0.014 to +0.123)|
|Day Spearman|0.275|0.178|−0.098 (−0.343 to +0.152)|
|Night centered RMSE (pp)|3.688|3.688|0|
|Night Spearman|0.108|0.108|0|

Both daytime metrics improved in 10 of 28 windows with rank variation. Among pairs separated by ≤125 km with distinct observed frequencies, correct daytime order changed from 76 to 71 of 147. Pairs share stations. Reallocating within 17 compact groups (57 sites) raised RMSE from 1.117 to 1.205 pp and lowered mean rho from 0.187 to −0.124 (14 informative groups). Strict vertical support left just 2 groups of three. JapanWest (17 sites) improved from 1.787 to 1.756 pp and from 0.149 to 0.370 in rank, an exploratory regional finding. JapanEast had constant daytime observations.

Windows are geographic approximations. Means describe the station sample, with no gridded area guarantee. Each window receives equal weight. The 10,000 bootstrap draws resample parent windows. Daytime SAT uses 2016 and 2020 samples, frozen MCI spans 1991–2020 and the ISD reference covers 2023–24. Labels require fog reports plus visibility below 1 km and exclude reported precipitation. Observation practices may vary. No probability calibration.

[Summary](results/rank_summary.csv) · [Regional scores](results/rank_regions.csv) · [Code](rank_score.py). Run `python rank_score.py` with numpy, pandas and scipy to regenerate the scores and out/predictions.csv from the archived station files.

```text
BOTH compact day ['AppNorth_1', 'Balkans_2', 'JapanWest_6', 'JapanWest_7']
CI compact day rmse 17 12 0.08830105970651746 [-0.02149272  0.25189062]
CI compact day rho 14 11 -0.3111415147049047 [-0.9047161   0.23748611]
CI compact night rmse 17 12 0.0 [0. 0.]
CI compact night rho 14 11 0.0 [0. 0.]
BOTH main day ['AlaskaCoast', 'AppNorth', 'Arizona', 'BCcoast', 'BlackSea', 'EastAfrica', 'Gansu', 'JapanWest', 'NZ', 'Wyoming']
CI main day rmse 32 32 0.05260727523737145 [-0.0136254   0.12312153]
CI main day rho 28 28 -0.09785281993374677 [-0.34310417  0.15201196]
CI main night rmse 32 32 0.0 [0. 0.]
CI main night rho 28 28 0.0 [0. 0.]
BOTH strict day []
CI strict day rmse 2 2 0.0 [0. 0.]
CI strict day rho 2 2 0.0 [0. 0.]
CI strict night rmse 2 2 0.0 [0. 0.]
CI strict night rho 2 2 0.0 [0. 0.]
```
