# Independent validation of the fixed 50% frequency correction

[Protocol](../mekong_protocol.md) · [Stations](https://github.com/zuizui0223/kiri/actions/runs/51517807239) · [GLO-90 and 20 ERA5 model-level shards](https://github.com/zuizui0223/kiri/actions/runs/51517990024) · [48 corrected surface shards](https://github.com/zuizui0223/kiri/actions/runs/51518418429) · [Evaluation](https://github.com/zuizui0223/kiri/actions/runs/51519423091), artifact 17739549397. Verified all primary scores from exported predictions.

The initial surface extraction failed because 12 UTC on the preceding day sometimes still had daylight. Requiring a dark-to-light crossing identified exactly one sunrise per station-day and corrected 566 of 48,246 indices on 106 days. All surface shards were recomputed, with no coefficient, target or station changes. Use only terrain and met-* from the initial run.

NOAA Global Hourly, new stations in Thailand (43), Vietnam (19), Laos (3) and Cambodia (1). Same archive and years as eastern China, geographically separate sites. Elevation 1.8–741.9 m. Four geographic quadrants. 93,806 usable reports after excluding 16 unknown weather labels under low visibility. Visibility below 1 km with MW 41–49 or AW 30–35. 428/430 events at 07 local time, two at 13. Retrospective annual reconciliation on matched hours. No high mountain, all-day or forecast inference.

|Year|Model|Pooled AP|Macro Spearman|MAE pp|
|---|---|---:|---:|---:|
|2021|Horizontal|.043721|.327863|2.087423|
|2021|Half|.038832|.243190|1.229100|
|2024|Horizontal|.043859|.491425|2.106975|
|2024|Half|.032335|.365006|1.259659|

No joint improvement. Retain horizontal as reference. Station-year mean probabilities match the arithmetic midpoint to <1e-12. Within-station time ranks and AP are preserved, but cross-site pooling changes prioritization. Station-weighted observed, horizontal and half frequencies (%) are 0.460, 2.526, 1.517 in 2021 and 0.455, 2.467, 1.478 in 2024. The correction reduces overprediction while weakening spatial ranking.

Paired 2,000-draw within-region station bootstrap intervals exclude zero for MAE improvement in both years and for AP and rank deterioration in 2024. Every single-station omission retains the three signs each year. Hybrid refers to full adjustment for comparison only. No product change.
