# V0.29 — pre-2021 recurrence of frozen observed fog contrasts

V0.28 first attempt failed on WorldClim raster timeout; retry 49068064315 uses the original hash-pinned raster archives with bounded transfer retry. Full numerical CI also failed only because networkx was missing from requirements; f1fa9ef2 adds this declared dependency. No matching thresholds changed. British V0.25 recorder job still running at checkpoint.

Direct calculation from archived V0.12 pair table (artifact 16635355726), V0.10 British weather (16634880881), V0.19 expanded weather (16648102350), V0.22 historical weather (16654200417). Freeze original British pairs; compare equal-year rate differences in 2015–20 on years supported at both endpoints. Keep all pairs, stable subset, and strong stable subset; require at least three common years, all-six sensitivity. Recent orientation replay. Do not fill unsupported years or rematch.

| Scheme | Original pairs | Earlier >=3 common years | Same direction across all three periods | Stable subset supported / concordant |
|---|---:|---:|---:|---:|
| annual | 30 | 13 | 10 | 11 / 10 |
| seasonal | 32 | 14 | 9 | 11 / 9 |

Stable subsets with six common earlier years: annual 6 supported / 5 concordant; seasonal 6 / 4. Median historical contrast oriented by 2021–22 direction for >=3-year stable subset +0.618 pp in both schemes. Earlier availability determined by survey geography and coverage, not species response; no new independent biological data.

Using V0.26 missing-vs-known rate assumption delta=.01, require orientation identifiable in all three phases: 10 of 11 annual stable pairs jointly identifiable, nine concordant; 10 of 11 seasonal stable pairs identifiable, eight concordant. Delta=.05: four identifiable and four concordant in each. Delta=1 unrestricted: zero jointly identifiable. All-six annual stable subset at delta=.01: 6 identifiable, 5 concordant; seasonal 6,4. Bounds computed only on mutually supported historical years, not all planned six years. Periods use same calendar years but not necessarily same exact report slots. These are conditional sensitivity bounds, not error confidence intervals, no missing-not-at-random proof.

This is retrospective temporal corroboration of observed environmental contrasts, not a new fog selection or evidence of organism adaptation. Keep V0.14 biological estimates unchanged. For a future ecological design, prioritize independently validated observed fog contrasts and spatial support. Do not impose this post hoc historical check as a new positive-species filter.
