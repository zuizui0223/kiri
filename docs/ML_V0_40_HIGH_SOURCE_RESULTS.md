# V0.40 — fixed high-elevation source enrichment

## Outcome and research decision

**The fixed acquisition succeeded, but the prespecified source-support screen did not pass.** All 48 new high-elevation candidates were retrieved and decoded. Twenty-one meet the frozen annual and monthly label-coverage rules. Added to the unchanged V0.39 cohort, they provide a **maximum of 28 high stations**, below the required 30, before weather support is considered. This is the only failed component of the dense source-support gate.

The source collection is informative despite that stop. Potential high support increases from seven to 28 stations across six geographic zones. Dense-positive high stations increase from three to 19 across four zones. The remaining constraint is the number of high stations with adequately supported annual responses. Weather acquisition cannot increase this label-qualified ceiling.

The experiment therefore ends with its registered source-support result. No V0.40 weather was requested, no new source features or calibrators were produced, and no V0.40 target predictions or error comparisons were calculated. The last evaluated models remain those reported in [V0.39](ML_V0_39_SOURCE_HARMONIZATION_RESULTS.md). V0.40 does not measure either a gain or a loss in target prediction accuracy.

The 30-station threshold is the feasibility rule fixed for this experiment. It is not a universal statistical boundary. It remains unchanged after observing the new data.

## Locked design and execution

The [protocol](ML_V0_40_HIGH_SOURCE_PROTOCOL.md), [machine-readable rules](evidence/ML_V0_40_protocol.json), exact [48-station plan](evidence/ML_V0_40_high_source_plan.json), acquisition/conditional analysis code, workflow and tests were locked in [commit 54f244ec2cdc9b4da846263fd192faae9ee9f90a](https://github.com/zuizui0223/kiri/commit/54f244ec2cdc9b4da846263fd192faae9ee9f90a) before acquiring the new observations. The candidate list itself was already frozen in V0.39 from metadata. It excludes identities, potential aliases and two-degree blocks of all 520 original sources and all 501 targets.

[Actions run 49303581044](https://github.com/zuizui0223/kiri/actions/runs/49303581044) completed successfully from **23:00:49 to 23:04:40 JST on 14 December 2026**. Preflight passed 31 focused tests and verified the candidate, baseline and target input hashes. Seven jobs succeeded: preflight, four acquisition shards, assembly and screening. The five downstream jobs—profiles, surface, features, freeze and evaluate—were intentionally skipped because the screen returned `proceed=false`.

Workflow success means that the locked experiment executed correctly; its scientific support gate failed. Weather is recorded as **not requested because the source gate failed**, not as a retrieval failure. No candidates were replaced, no follow-up stations were added, and no smaller exploratory model was fitted.

The 2025 target labels and V0.38/V0.39 results were already known before this protocol. This remains retrospective benchmark development, even though the new source acquisition followed a locked plan.

## Acquisition, eligibility and retained denominators

All 48 candidates are at least 1,500 m high. Each received the same documented GHCNh decoding, the full 2019 hourly inventory and the frozen night mask: UTC hours divisible by three and solar elevation at most −5 degrees. Sparse responses use the 48 sampled UTC dates (days 1, 8, 15 and 22 in each month); dense references use all other dates. Historical partial-year records retain the full-year frame.

A new station is label-eligible when acquisition/decoding succeeds, at least 70% of its nominal dense night slots are known, at least ten months each have at least half their dense slots known, and at least 30 sparse slots are known. The later weather coverage and finite-feature requirements were not reached.

| Source stage | Result |
|---|---:|
| Preselected new high stations | 48 |
| Retrieved and decoded | **48 / 48** |
| Acquisition minimum | 39 / 48 — passed |
| Label-eligible additions | **21 / 48** |
| Additions with some dense labels but insufficient coverage | 15 |
| Additions with no known dense labels | 12 |
| Original source ledger retained | 520 |
| Combined ledger retained | **568** |
| Unchanged baseline fitting cohort | 74 |
| Largest potential augmented cohort before weather | **95** |

The original 74 baseline stations retain their prior responses and features. The eight documented-only stations excluded in V0.39 remain excluded. All 21 eligible new stations are retained in the potential cohort, including five with no positive dense report. The new eligible elevations range from **1,503 to 4,273 m**.

Names such as `fit_ids` and `augmented_fit` in the screen's machine-readable output describe the potential fitting set under assumed complete weather support. They do **not** mean that this set was fitted. The 95-site and 28-high-site counts are upper bounds on what the fixed weather stage could retain.

## Which support criterion failed

| Dense source-support criterion | V0.39 baseline | Potential V0.40 cohort | Frozen V0.40 minimum | Screen |
|---|---:|---:|---:|---|
| All stations | 74 | 95 | 30 | Pass |
| All geographic zones | 22 | 22 | 5 | Pass |
| Dense-positive stations | 46 | 62 | 5 | Pass |
| **High stations** | **7** | **28** | **30** | **Fail** |
| High geographic zones | 4 | 6 | 5 | Pass |
| Dense-positive high stations | 3 | 19 | 10 | Pass |
| Zones with dense-positive high stations | 2 | 4 | 3 | Pass |

The sparse response also passes its positive-support thresholds: 39 positive stations overall and 11 positive high stations across four zones, versus minima of five overall, five high and three positive high zones. It fails the same 28-versus-30 high-site count. Neither family is available for V0.40 fitting.

The deficit is two stations at the all-source label stage. That arithmetic does not authorize a two-station top-up, guarantee weather-qualified support, or establish that target-zone-excluded fits would be supported. Those fits require their own frozen gates after excluding the relevant source zone and were not attempted.

![Fixed source acquisition and the preweather support ceiling](figures/ML_V0_40_source_support.png)

## Missing records are not observations of fog absence

All 27 excluded stations have dense known-slot coverage below 70%. Twenty-five also fail the ten-month criterion, and 21 also have fewer than 30 known sparse slots; those reasons overlap. The mutually exclusive description is **12 stations with zero known dense slots and 15 with partial but insufficient dense coverage**.

Eight excluded stations nevertheless contain **555 positive dense reports**. Two of them, `16134099999` and `16344599999`, contain 174 and 328 positive reports, respectively, but dense coverage is only 58.30% and 61.09%, with eight and seven qualifying months. Their positive observations are retained in the ledger; they cannot supply the required annual responses under the frozen rules. Exclusion is not evidence that these mountains are fog-free.

| Dense-reference slots | All 48 candidates | Eligible 21 | Excluded 27 |
|---|---:|---:|---:|
| Nominal three-hour night slots | 55,701 | 24,030 | 31,671 |
| Known fog-positive | 911 | 356 | 555 |
| Known fog-negative | 25,931 | 21,982 | 3,949 |
| Unknown | 28,859 | 1,692 | 27,167 |
| Stations with positive reports | 24 | 16 | 8 |
| Stations with known labels but no positive report | 12 | 5 | 7 |
| Stations with no known dense label | 12 | 0 | 12 |

These are pooled reporting counts used to audit coverage, not a pooled estimate of mountain fog frequency. Unknown slots remain unknown. Even a qualifying station with zero observed positives is not proven to have zero annual physical fog occurrence.

### What makes an excluded slot unknown

A read-only diagnostic joined the existing unknown slots to the archived raw records on the same rounded-hour, ±20-minute lattice. It left all frozen labels and explicit decoder reasons unchanged. The generic `no_supported_routine_report` reason was separated into absence of an archived report and presence of reports without usable visibility fields.

| Mutually exclusive cause among excluded stations | Unknown dense slots |
|---|---:|
| No archived raw report within ±20 minutes | 14,195 |
| Archived reports present, but no visibility value | 11,772 |
| Visibility quality control rejects the value | 882 |
| Undocumented weather token | 111 |
| Weather quality control rejects the value | 17 |
| Fog definition remains unresolved | 190 |
| **Total** | **27,167** |

The first two availability categories account for **25,967 / 27,167 = 95.6%** of unknown dense slots at the excluded stations. This explains why a successful archive download does not imply usable annual fog support. It does not identify physical weather during missing slots or justify recoding those slots. The categories count nominal slots, not raw report records, and their order is diagnostic rather than causal.

## Geographic support

| Frozen candidate zone | Planned / retrieved | Label-eligible additions | Dense-positive eligible additions | Sparse-positive eligible additions |
|---|---:|---:|---:|---:|
| 1:2 | 1 / 1 | 0 | 0 | 0 |
| 1:4 | 16 / 16 | 12 | 12 | 6 |
| 3:2 | 1 / 1 | 0 | 0 | 0 |
| 3:4 | 10 / 10 | 3 | 2 | 2 |
| 4:3 | 1 / 1 | 0 | 0 | 0 |
| 4:4 | 19 / 19 | 6 | 2 | 1 |
| **Total** | **48 / 48** | **21** | **16** | **9** |

Zones are the existing 60-degree longitude by 30-degree latitude grid, not countries or independent mountain systems. The new eligible stations occupy three of the six candidate zones. Together with baseline high stations they occupy six zones, with counts `1:2 = 1`, `1:3 = 4`, `1:4 = 13`, `3:3 = 1`, `3:4 = 3`, and `4:4 = 6`. Broad geographic representation does not follow simply from passing a minimum zone count.

The country table retains the source metadata's original country codes; those codes must not be silently reinterpreted as modern ISO codes. It provides station-level provenance, not another selection or inference stratum.

## Interpretation and next research priority

This experiment establishes that the metadata-selected list contains 21 additional high stations with usable documented annual label support, including 16 with positive dense-reference reports. It also establishes that the fixed list does not meet the intended enriched-fit gate once actual reporting coverage is assessed. The added positive examples cannot by themselves answer whether enrichment improves prediction.

The next source-development design should address annual reporting availability and regional redundancy in a separately fixed acquisition frame. It should preserve this failed experiment, account for weather attrition and source-zone exclusion, and avoid selecting individual additions from target errors or from positive fog counts. Filling the numerical deficit alone would not address these other constraints. No such new acquisition is part of V0.40.

The endpoint remains three-hour nighttime **fog-report frequency**. This experiment does not establish physical cloud immersion, hourly episode duration, water deposition, ecological response, spatially independent prediction, or a 90 m mountain product. Earlier target performance findings and their limitations remain unchanged.

## Verification and reproduction

The complete raw-data audit checked all four acquisition ZIP digests, all 48 response-body and compressed-file hashes, source sidecars, canonical headers, row widths, provenance, decoded outputs and monthly counts. It reread **712,394 original records** in **434,470,975 uncompressed bytes**. Applying the frozen decoder reproduced every stored annual fog vector and unknown-reason vector. All 48 complete annual grids contain **420,480 hourly rows** in total. This checks reproducibility of the declared endpoint, not its equivalence to physical fog truth.

A separate verifier imports no project analysis functions, loads no model objects and makes no new data requests. It independently reconstructs the solar-night masks, sparse/dense denominators, known and positive counts, supported months, missing-label bounds, source cohorts and gates. It confirms the exact 520-row baseline ledger, unchanged 74 fitting IDs and features, 568-row combined ledger, all 48 candidate identities, and all five baseline byte hashes. It correctly reproduces `proceed=false`. The compact archive was extracted separately; every archive entry hash passed, and the verifier produced the same JSON result from those packaged files.

The [replay archive](evidence/ML_V0_40_source_replay.zip) includes the full decoded hourly inventories, manifests and provenance, the frozen plan, assembled reference/screen, and the unchanged baseline files. It omits the original raw PSV bodies, which remain in the acquisition artifacts linked by the Actions run. Consequently, offline verification from this compact archive explicitly records `raw_decoder_reapplied=false`; raw-body reproduction is documented separately by the source artifact audit. The included baseline model bytes are hashed without deserialization and are not a newly fitted V0.40 model.

After extracting the archive to `replay`, run from the repository root:

```bash
python scripts/verify_v040_source_support.py \
  --baseline replay/baseline \
  --reference replay/reference \
  --screen replay/screen \
  --shards replay/shards \
  --preflight replay/plan \
  --protocol replay/protocol/ML_V0_40_protocol.json \
  --out replay/verification.json
```

The saved raw-audit tables and mutually exclusive cause totals can also be checked without raw-body access:

```bash
python -m scripts.audit_v040_source_artifacts \
  --mode verify --out replay/raw_audit
```

Full raw reproduction additionally requires the four original `high-source-labels-v040-N` ZIP artifacts. Place them under `replay/shards` and extract each into its matching `shard_N` directory. The compact archive already preserves their verified download receipts. The [raw audit CLI](../scripts/audit_v040_source_artifacts.py) can then run in `--mode all` with those shards, the frozen plan, the screen directory and a fresh output directory. It reads archived observations only. The reporting pass reused the completed raw replay and verified the saved audit outputs; it did not repeat the original acquisition.

## Evidence

- [Acquisition summary](evidence/ML_V0_40_reference_summary.json), [acquisition manifest](evidence/ML_V0_40_reference_manifest.json), and [all 48 reference rows](evidence/ML_V0_40_reference_sites.csv.gz).
- [Executed screen summary](evidence/ML_V0_40_screen_summary.json), [screen manifest](evidence/ML_V0_40_screen_manifest.json), and [all 568 source rows](evidence/ML_V0_40_source_label_ledger.csv.gz).
- [48-station coverage and exclusion table](evidence/ML_V0_40_new_source_eligibility.csv), [zone support](evidence/ML_V0_40_new_source_zone_support.csv), [original country-code support](evidence/ML_V0_40_new_source_country_support.csv), and [coverage interpretation audit](evidence/ML_V0_40_support_audit.json).
- [Mutually exclusive unknown-slot causes](evidence/ML_V0_40_unknown_slot_causes.csv) and [cause summary](evidence/ML_V0_40_unknown_slot_summary.json).
- [Source artifact audit](evidence/ML_V0_40_source_artifact_audit.json), [raw-audit reproduction CLI](../scripts/audit_v040_source_artifacts.py), [independent verification](evidence/ML_V0_40_independent_verification.json), and [execution/artifact receipt](evidence/ML_V0_40_execution.json).
- [Compact decoded replay archive](evidence/ML_V0_40_source_replay.zip), [independent verifier](../scripts/verify_v040_source_support.py), and [figure source](../scripts/plot_v040_source_support.py).
- [Completed Actions run, including original raw response bodies](https://github.com/zuizui0223/kiri/actions/runs/49303581044).
