# V0.37 — completed 2025 mountain reference acquisition and support diagnosis

## Outcome

All **501 planned GHCNh station-year files**, including all **180 stations at or above 1,500 m**, were acquired and decoded. The fixed hourly-reference primary analysis is **blocked**: only **29 high-elevation stations** meet the reference coverage requirements, below the prespecified minimum of 30. They span seven zones and include 24 stations with positive fog reports; those two gates pass.

This is a completed observation-support result, not a failed or successful prediction result. The workflow correctly skipped ERA5 profiles, surface predictors and model evaluation. No target model was fitted, no station was substituted and no gate was relaxed. V0.36's earlier independent spatial-support failure also remains unchanged: V0.37 is a separate temporal study in previously exposed blocks.

[Completed run 49182455640](https://github.com/zuizui0223/kiri/actions/runs/49182455640) used commit `d0fc37a9b5318823436d40705fff539fb9c93a92`. The plan stage passed all 21 focused tests and reproduced plan SHA-256 `a056aaf9780a76b862208876782b8a8aa675ecaf761f003311b48235d631d09e`. All four acquisition jobs and the reference gate job succeeded. The gate result is scientifically false even though execution succeeded.

The design is in [ML_V0_37_TEMPORAL_MOUNTAIN_2025.md](ML_V0_37_TEMPORAL_MOUNTAIN_2025.md). The initial preflight failure and provenance-only correction occurred before acquisition and are recorded there and in [the correction evidence](evidence/ML_V0_37_provenance_correction.json).

## Fixed hourly-reference support

A station must have a known fog endpoint at least 70% of eligible reference hours and at least 10 months with half or more of their reference hours known. Reference hours are nighttime hours outside all 48 sampled UTC dates. Unknown reports remain unknown.

| Elevation band | Planned and retrieved | Coverage-qualified stations | Their zones | Their positive stations |
|---|---:|---:|---:|---:|
| Below 500 m | 181 | 53 | 23 | 34 |
| 500 to below 1,500 m | 140 | 25 | 10 | 21 |
| At least 1,500 m | 180 | 29 | 7 | 24 |
| All bands | 501 | 107 | 24 | 79 |

Both overall and high-elevation retrieval are 100%, above their 80% gates. The missing criterion is the 30-site high-elevation reference requirement. The two nearest excluded high sites have annual known fractions of 0.693906 and 0.691388, despite 11 months passing monthly coverage. They remain excluded under the fixed 0.70 requirement.

Only 16.1% of the 180 high-elevation candidates qualify. Of these 29, 17 have US station identifiers; the largest geographic zone contains 15 of 29 stations (51.7%). These are properties of this frozen candidate frame, not a census of all mountain observation networks.

The complete 501-site denominator and relevant reference counts are preserved in [ML_V0_37_reference_sites.csv](evidence/ML_V0_37_reference_sites.csv).

## Why the high-elevation reference is sparse

Across all 180 high-elevation stations, there are **632,910 eligible hourly reference opportunities**, of which **162,069 are known** (25.61%). Fifty-seven stations have no known reference endpoints. The 29 qualifying stations account for 92,848 known hours out of 101,519 opportunities (91.46%).

Of the 151 excluded high sites, 144 fail both annual and monthly coverage requirements; seven pass monthly coverage but remain below 70% annually. The excluded sites' pooled monthly known fraction stays between 11.54% and 14.84% throughout the year. Their pooled Q1 and Q4 fractions are 13.10% and 13.62%, respectively. The broad support failure is therefore not concentrated in a single late-year drop. These period comparisons are descriptive: denominators vary with night length, and the eligible/ineligible split itself uses full-year coverage.

### Exact nominal-hour attribution

There are 470,841 unknown high-elevation reference hours. Of those, 455,367 lack a candidate supported routine report. The frozen raw PSV files were joined to the exact nominal-hour lattice to distinguish the first missing requirement:

| First unmet condition | Reference hours | Fraction of all unknown high hours |
|---|---:|---:|
| No raw record in the fixed ±20-minute window | 341,641 | 72.56% |
| Raw record present, but no visibility value | 107,199 | 22.77% |
| Visibility present, but no eligible routine report type | 128 | 0.03% |
| Visibility source unsupported | 792 | 0.17% |
| Visibility source-station identity unverified | 5,607 | 1.19% |
| Geometry mismatch | 0 | 0.00% |
| Subtotal lacking a candidate supported routine report | 455,367 | 96.71% |

The first two categories explain **95.33% of all unknown high-elevation reference hours**. The remaining 15,474 hours have a candidate report but an unknown endpoint: visibility QC 8,000; fog-definition ambiguity 5,037; undocumented weather tokens 2,161; weather provenance conflicts 261; weather QC 14; excluded legacy code 99 one. Every unknown hour is accounted for without changing decoding rules.

The absence category means no record within the prescribed matching window, not that no observation exists at any other time. These are nominal-hour counts, not raw-record counts. Source 999 contributes only 5,136 of 768,523 nonblank raw visibility records in the high band (0.67%); it is not the dominant explanation for this support failure.

The [hour attribution table](evidence/ML_V0_37_high_missing_hours.csv), [source/QC diagnostics](evidence/ML_V0_37_source_diagnostics.json), and [monthly coverage table](evidence/ML_V0_37_monthly_coverage.csv) retain the distinctions between records, nominal hours and stations.

## Follow-up cadence feasibility — descriptive, after acquisition

After the hourly primary gate failed, a separate availability audit retained all 501 stations, the original decoded endpoints and the existing night/reference-date mask. It counted support on fixed UTC grids: every hour, hours divisible by three, and hours divisible by six. The same annual 70% and monthly 10-month coverage rules were applied for descriptive comparability. No model predictions were generated.

| Reference time grid | All coverage-qualified stations | High-elevation stations | High-elevation zones | High-elevation positive stations | High sites gained/lost versus hourly |
|---|---:|---:|---:|---:|---:|
| Every hour — original primary | 107 | 29 | 7 | 24 | 0 / 0 |
| Every three hours at fixed UTC hours | 163 | 54 | 12 | 28 | 25 / 0 |
| Every six hours at fixed UTC hours | 179 | 62 | 11 | 28 | 35 / 2 |

This demonstrates that the reference time grid materially affects which mountain stations have sufficient observed support. Coarsening is not uniformly beneficial: the six-hour grid loses two of the original high sites and has fewer high-elevation zones than the three-hour grid.

For the 25 high sites gaining support on the three-hour grid, that grid retains 85.31% of all known hourly labels while retaining 33.09% of nominal reference hours. Their pooled known fraction changes from 35.74% on the hourly grid to 92.13% on the three-hour grid; the off-grid fraction is 7.85%. This is evidence of strong time-grid concentration in this descriptively selected subgroup. It is not evidence that all mountain data are recoverable by coarsening.

**The 54- and 62-site figures do not make V0.37 pass.** These grids were examined after the labels were opened and define different time-specific report estimands. They provide feasibility evidence for a separately declared protocol. They do not establish predictive performance, unbiased frequency across all night hours, event duration, or fog water content.

A concrete candidate for the next protocol is the fog-report frequency on a fixed three-hour nighttime grid, with the same temporal definition applied to source calibration and target evaluation. Its label-availability rule, source/target split, comparisons and missingness analysis must be declared separately. This outcome should remain a failed hourly-reference support result even if a later protocol succeeds.

Full cadence counts, all three grids and all elevation bands are in [ML_V0_37_cadence_summary.json](evidence/ML_V0_37_cadence_summary.json).

## Reproducibility and retained evidence

The reference artifact is `ghcnh-temporal-reference-v037`, ID `16705036701`, ZIP SHA-256 `2140ae9d88f4f4a0b77434ed73f5b9c9b46880244538c05066360bb19551d321`. The four `ghcnh-temporal-labels-v037-*` artifacts contain the full original response archives, provenance, complete hourly decoded files, token inventories and unknown-reason counts. All five downloaded ZIP hashes were independently verified; artifact IDs and hashes are recorded in [ML_V0_37_summary.json](evidence/ML_V0_37_summary.json).

The observation-support, monthly and cadence audits use only these archived files. They replay all 501 original hourly-reference results. The monthly replay checks 4,388,760 decoded rows; the raw-record audit verifies raw response hashes and exactly reconciles the 455,367-hour decomposition with zero residual. No new fitting or additional data acquisition is hidden in these diagnostics.

Given the frozen plan directory, reference artifact directory and a parent directory containing the four shard directories:

```bash
python -m scripts.physics_ml_ghcnh_support_audit \
  --root PLAN --refs REFERENCE --shards SHARDS_PARENT --out SUPPORT_AUDIT
python -m scripts.physics_ml_ghcnh_monthly_support \
  --refs REFERENCE --shards SHARDS_PARENT --out MONTHLY_AUDIT
python -m scripts.physics_ml_ghcnh_cadence_audit \
  --refs REFERENCE --shards SHARDS_PARENT --out CADENCE_AUDIT
```

The audit scripts are deliberately outside the automatic temporal-evaluation workflow paths. Documenting the completed support result does not launch another acquisition or change the primary evaluation gate.
