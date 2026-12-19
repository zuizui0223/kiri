# Hokkaido formation proxies

The [original pilot](https://github.com/zuizui0223/kiri/actions/runs/50554807425) used 20 dates at three-day intervals starting June 1, 2024 UTC, at 00 and 18 UTC (09 and next-day 03 JST). Reference = routine METAR FG/FZFG with visibility <1 km, excluding ambiguous records. The common panel retains the original valid AHI cloud top and GFS cloud base filter. The all-report fallback uses ERA5 for every record, adding the contact flag only when available.

[ERA5 extraction](hokkaido_env.py) samples nearest 0.25° cells at the archived hours. [Terrain](hok_features.py) uses Copernicus GLO-90 and an upstream land mask. [Rules](hok_score.py) were fixed before scoring formation proxies. All require 2 m dewpoint depression ≤2 K and low cloud cover ≥0.5.

- Valley candidate requires 10 m speed ≤3 m/s, site ≥10 m below median 3 km ring, and either boundary layer ≤200 m or a positive 975 hPa minus 2 m temperature difference when the level is above ground.
- Marine candidate requires ≥2 m/s and ≥50% ocean along the upstream 1–80 km path.
- Mountain candidate requires ≥2 m/s and ≥30 m elevation gain over mean upstream terrain sampled at 1–5 km.
- Combined accepts original contact or any candidate. Simple accepts original contact or the common moisture and low cloud criteria. Candidates may overlap. No station fog measurements enter the rules. ERA5 can assimilate station weather, so this is a retrospective diagnostic.

Balanced accuracy averages sensitivity and specificity. F1 measures positive-class agreement. Rank correlations compare station means. Bootstrap differences resample local dates or stations 10,000 times, omitting draws lacking either class. Very few fog cases, airport locations and unequal sampling across hours limit inference. The labels cannot establish true formation type.

## Result

Of 280 reports, 272 had determinate outcomes (11 fog), 144 met the original common filter (8 fog). Combined raised balanced accuracy from 0.482 to 0.548 and station Spearman from 0.028 to 0.425 but produced 38 false alarms for 3 hits. The three hits all occurred at RJCK and satisfied both the marine and mountain rules. Excluding RJCK left two positives and zero hits. Combined minus contact 95% bootstrap intervals span zero for local dates (−0.118 to 0.286) and stations (−0.142 to 0.144). Simple scored 0.662. The 272-report fallback scored 0.596 vs 0.682 using moisture and low clouds alone. No support for product deployment.

[Scoring run](https://github.com/zuizui0223/kiri/actions/runs/50555291702) · [Cases](results/hok_cases.csv) · [Scores](results/hok_metrics.csv). Run python hok_score.py from the repo with pandas and numpy. The committed cases exclude ambiguous labels and preserve forecast and satellite eligibility as Boolean flags. Upstream [ERA5](https://github.com/zuizui0223/kiri/actions/runs/50555040885) and [terrain matching](https://github.com/zuizui0223/kiri/actions/runs/50555144062) rely on public data and temporary artifacts.
