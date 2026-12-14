# V0.40 — fixed high-elevation source enrichment

## Question and lock timing

V0.39's common source cohort contains 74 stations, including seven high stations in four zones and only three dense-positive high stations. V0.40 asks whether adding the separately frozen high-elevation candidates improves the unchanged 2025 mountain benchmark. This is an incremental comparison that changes source sample size, geography and composition together; it does not identify an elevation-specific or sample-size-only causal effect.

The protocol, candidate plan, source acquisition and complete conditional feature/fitting/evaluation implementation are committed before acquiring any observation or weather values for the 48 candidates. The candidates were already fixed before V0.39's new observations and predictions. The 2025 labels and V0.38/V0.39 results are known: this remains a retrospective development benchmark. Their earlier results and failed support gates are retained.

## Fixed candidate frame and denominators

Use exactly the 48 rows of `ML_V0_39_high_candidates.csv`, SHA-256 `703f30fb27f1bbeba141b8b944ac34dce4094432620c1a1a02cd9a24b15aa40a`. Rebuild the selection from the existing metadata snapshot and verify byte identity of the resulting V0.40 plan before acquisition. The existing snapshot's SHA-256 is `0350a77517176002b3ca2d233f6615bc6f25d625cfe8d3af93fda327d6ebdb53`.

The selection uses 2019-overlapping historical identities, global one-to-one GHCNh mapping, the prior 0.001-degree/10-m geometry tolerances, 2019 file presence, elevation at least 1,500 m, the original regional exclusion, and the fixed rank. It excludes the identities and blocks of all 520 original sources and all 501 targets, together with potential GHCNh aliases. No outcome or target residual selects candidates. The 65 candidate identities in 48 two-degree blocks yielded one chosen identity per block; the original 24-per-zone cap binds no zone.

| Candidate zone | Fixed stations |
|---|---:|
| `4:4` | 19 |
| `1:4` | 16 |
| `3:4` | 10 |
| `1:2` | 1 |
| `3:2` | 1 |
| `4:3` | 1 |

All 48 remain in the acquisition, label and feature ledgers, including failures. Six lack WMO/ICAO aliases; exact verified ISD343 provenance remains allowed under the existing documented decoder. Four have partial-2019 history, including a single-day historical interval. All use the **full-year nominal denominator**; history is not permission to shorten their coverage denominator, remove a request or substitute another station.

The old source ledger remains all 520 rows. The combined ledger has **568 rows**. The baseline fit remains exactly V0.39's 74 common IDs and their original features/documented responses. None of the eight previously excluded documented-only eligible source stations is admitted. The augmented fit contains those same 74 stations plus every eligible new candidate, including zero-fog stations. Its metadata ceiling is 122 fitting stations, including 55 high sites across eight high zones.

## Source responses and acquisition

Acquire 2019 GHCNh observations for the fixed 48 IDs using the existing V0.35 documented parsing, source provenance and QC rules, with explicit year-2019 aliases. Keep raw response bytes, headers and hashes, original/compressed body hashes, failure records, and complete 8,760-hour decoded grids. No legacy counterpart is required for new stations.

Both source responses use UTC hours 00, 03, 06, 09, 12, 15, 18 and 21 and solar elevation at most −5 degrees. Sparse responses are ON the original 48 sampled UTC dates (days 1, 8, 15 and 22 of every month); dense responses are OFF those dates. Unknown labels remain unknown. A source reference rate is positive reports divided by known reports; its full nominal-slot count and missing-label bounds are retained.

Acquisition must successfully retrieve and decode **at least 39 of 48 requests** (the fixed 80% requirement). No replacements, alias expansion, looser QC, geometry changes or outcome-based ranking are allowed after observations. Failure to meet the gate is reported.

## Eligibility and enrichment gates

A new station is label-eligible only if its acquisition/decoding succeeds, dense-reference coverage is at least 70%, at least ten months each have half their dense slots known, and at least 30 sparse slots are known. Final eligibility additionally requires weather coverage at least 80% and finite values across the original 25-feature union. Preserve all qualifying zero-fog stations; positive-site thresholds apply to the whole eligible cohort and are never a selection rule for which eligible stations to retain.

The baseline is deliberately a limited-support comparator. It is not subjected retrospectively to a high-source gate that it cannot meet. The augmented all-source **dense** fit must satisfy all of:

- Acquisition of at least 39 of 48 candidates.
- At least 30 total fitting stations, five total zones and five dense-positive stations.
- **At least 30 high fitting stations in five high zones.**
- **At least ten dense-positive high stations spanning three high-positive zones.**

Relative to the baseline, this requires at least 23 newly eligible high stations and seven newly dense-positive high stations. These thresholds are feasibility conditions for the intended experiment, not evidence that predictions improve or that the selected sources represent all mountains.

An augmented **sparse** model additionally requires at least five sparse-positive fitting stations overall and **five sparse-positive high stations spanning three high-positive zones**. Failure of this sparse gate blocks sparse models/contrasts only. A valid dense primary and dense static-to-full comparison remain available.

### Pre-weather screen

Before requesting new weather, calculate the largest possible augmented fit from the baseline plus all label-eligible additions. If that superset already fails the acquisition or dense enrichment gate, stop at a completed source-support result. Record weather as **not requested because the source gate failed**, not as missing retrievals. Preserve all 48 candidate outcomes and their full nominal denominators; do not fit a smaller exploratory model or relax the gate. If the screen passes, acquire weather on the complete planned 48-station query frame and reapply the gates after feature coverage is known.

## Weather, fixed upstream models and fitting

The new meteorological feature calendar is the same 192 nominal six-hour times in 2019, at UTC 00/06/12/18, followed by the same nighttime mask. The fixed 48 geometries produce **4,131 station-time queries**, with 78–96 night queries per station. Do not extend meteorological sampling to three-hour cadence or discard queries based on observation labels.

Use the unchanged ERA5 profile, surface-route, preparation, geometry/intervention, frozen event scoring and station summarization path. The four upstream artifact families are the existing residual V0.48, exposure controls V0.14, geometry controls V0.15 and static context V0.19. Their model hashes are pinned to the V0.38 execution receipts. The upstream 2024 models are not refitted. Calculate all new station features before joining fog outcomes, and preserve nominal queries and failed/unsupported feature rows.

The six feature sets and 25-feature union remain unchanged. Python 3.11 and the six existing model-package versions are fixed. Site calibrators retain `StandardScaler`, `Ridge(alpha=10)`, square-root responses, equal station weighting, and clipped-to-[0,1]-then-squared predictions. No feature search, threshold tuning, target-based weighting or target refitting is introduced.

Reuse the exact V0.39 baseline models and verify their predictions against the archived V0.39 predictions. The baseline source features/responses/IDs remain byte-pinned. Augmented dense models use exactly the same augmented cohort across all six feature sets. If the sparse gate passes, its models use that same cohort rather than selecting a separate sparse-positive subset.

### Excluding the target zone

For baseline `C \ zone`, use the original general fitting requirements: at least 30 stations, five zones and five positive stations for the relevant response. For augmented `(C + additions) \ zone`, reapply the general and high-station/high-zone gates after exclusion. Each response has its own high-positive requirement: dense needs ten high-positive sites and sparse needs five, each across three high-positive zones. These family gates are independent; every contrast requires all participating families. Each arm uses its unchanged all-source fit only when that target zone was absent from that arm's source set. A present but unsupported excluded-zone fit cannot use this fallback.

If any required target zone lacks an eligible fit, block the entire corresponding excluded-zone model family. Retain all 501 target rows and all fixed target groups. Do not remove difficult target zones or let a blocked sparse family suppress a valid dense family. Report dense and sparse availability separately, with the source counts and reasons for each blocked zone.

## Unchanged target and registered comparisons

The target remains the pinned 501-station feature frame, its 43,680 original nighttime weather queries, the fixed V0.37 plan and V0.38 three-hour documented reference. All 163 reference-qualified stations remain eligible for evaluation: 54 high, 38 middle and 71 low. Reuse these inputs without new target weather, upstream target inference, selection, fitting or tuning. Score all weather-supported target rows before joining reference outcomes. Report actual baseline/augmented source overlap; excluding new-source overlap does not erase old baseline/upstream exposure.

**Primary group:** `all_source:high1500`.

**Primary contrast:** baseline documented dense static geometry → augmented documented dense static geometry. Primary statistic: equal-site MSE reduction; positive favors augmentation.

**Named secondary contrasts:** augmented documented sparse static → augmented documented dense static (only with sparse-family support), and augmented documented dense static → augmented documented dense full. They cannot replace a blocked or nonpositive primary. Report performance levels for the same six feature sets wherever their model family is supported.

Retain both fixed modes and all four altitude groups. Each inferential target group requires at least 30 stations, five zones and five reference-positive stations, plus availability of the compared source model families. Keep counts, availability and reasons for blocked groups/contrasts. Use the existing 2,000-draw regional bootstrap with seeds 613 and 628, equal-site/equal-zone summaries, fixed-prediction target-zone deletion diagnostics and the same three-hour missing-report sensitivity. They condition on the fitted source models and do not include source-fitting uncertainty.

## Interpretation and failure handling

This experiment can test the combined increment of the predefined high-source additions on an already inspected station benchmark. It cannot establish a causal effect of high-elevation composition alone, independent spatial generalization, physical fog truth, hourly duration, ecological effects, MCI or a 90 m product. Source support, successful execution and improved prediction are separate outcomes.

Report any failed stage as the result of the locked experiment, retaining original denominators and all successful data. No post-observation top-up selection, alternative primary, reduced support gate, shorter coverage denominator or unregistered evaluation is permitted. A passing primary and blocked excluded-zone comparison is a valid outcome. The 48 candidates are the full V0.40 acquisition frame, not a renewable candidate pool.
